# name: archive/eval/llm_bench/run_bench.py
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Zero-dependency real-LLM Shadow evaluation runner (Track A + Track B + PII-zero provenance)."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

from env_probe import (
    audit_pii_free,
    build_host_axis_fields,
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
from runtime_client import LlamaServerHandle, ShadowBenchDriver
from scoring import grade_response
from stats import (
    aggregate_track_a_records,
    aggregate_track_b_sessions,
    latin_square_stage_order,
    mcnemar_exact_two_sided,
)

SCHEMA_VERSION: int = 1
DEFAULT_MAX_TOKENS: int = 160
DEFAULT_SEED: int = 42
DEFAULT_TEMP_MILLI: int = 0
DEFAULT_CTX_SIZE: int = 8192
DEFAULT_GPU_LAYERS: int = 99
DEFAULT_TURN_DEADLINE_MS: int = 90_000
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


def _validate_acquisition_manifest(
    manifest_path: Path,
    repo_root: Path,
    selected_models: set[str] | None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    engine = data["engine"]
    if not is_permissive_license(engine.get("license", "")):
        raise ValueError(f"engine license is not in Positive-Only allowlist: {engine.get('license')}")

    models: list[dict[str, Any]] = []
    for entry in data["models"]:
        mid = entry["model_id"]
        if selected_models is not None and mid not in selected_models:
            continue
        if not is_permissive_license(entry.get("license", "")):
            raise ValueError(f"model `{mid}` license is not in Positive-Only allowlist")
        full = repo_root / entry["path"]
        if not full.is_file():
            raise FileNotFoundError(f"model file missing: {entry['path']}")
        models.append(entry)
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
) -> dict[str, Any]:
    ablation_code = 1 if stage in ("1a", "1b") else int(stage)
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
    )
    reply = driver.send_command(warm_cmd)
    _safe_reset_and_erase(driver)
    return {
        "ok": bool(reply.get("ok")),
        "elapsed_ms": (reply.get("telemetry") or {}).get("elapsed_ms"),
        "error": reply.get("error"),
    }


def _execute_turn_non_crashing(
    driver: ShadowBenchDriver,
    turn_cmd: dict[str, Any],
    timeout_sec: float,
) -> tuple[str, dict[str, Any] | None, str | None]:
    try:
        reply = driver.send_command(turn_cmd, timeout_sec=timeout_sec)
    except (TimeoutError, RuntimeError, OSError, json.JSONDecodeError) as exc:
        return "", None, f"{type(exc).__name__}:{exc}"
    if not reply.get("ok"):
        return "", None, str(reply.get("error") or "turn_failed")
    return str(reply.get("text", "")), reply.get("telemetry"), None


def _run_track_a_for_model(
    driver: ShadowBenchDriver,
    model_alias: str,
    suite: dict[str, Any],
    *,
    max_tokens: int,
    seed: int,
    temperature_milli: int,
    turn_timeout_sec: float,
    ndjson_sink: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    cases: list[TrackACase] = suite["track_a"]
    headers = suite["stage1b_neutral_headers"]
    neg_markers = suite["whitebear_negation_markers"]
    records: list[dict[str, Any]] = []
    logical_sec = 2_000

    for idx, case in enumerate(cases):
        order = latin_square_stage_order(idx, TRACK_A_STAGES)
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
                anchor=case.anchor_text if stage == "2" else None,
                pull=case.pull_text if stage == "2" else None,
                deny=case.deny_text if stage == "2" else None,
            )

            text, telemetry, error = _execute_turn_non_crashing(driver, cmd, turn_timeout_sec)
            grade = grade_response(
                text,
                case.lang,
                case.anchor_terms,
                case.pull_terms,
                case.deny_direct_terms,
                case.deny_ecosystem_terms,
                error=error,
                negation_markers=neg_markers,
            )
            if telemetry is not None:
                ndjson_sink.append(telemetry)
            records.append(
                {
                    "track": "A",
                    "case_id": case.case_id,
                    "topic_id": case.topic_id,
                    "lang": case.lang,
                    "direction": case.direction,
                    "stage": stage,
                    "latin_order": order,
                    "latin_position": pos,
                    "user_prompt_sent": user_prompt,
                    "response_text": text,
                    "error": error,
                    "grade": grade.to_dict(),
                    "telemetry": telemetry,
                }
            )
    return records


def _run_track_b_for_model(
    driver: ShadowBenchDriver,
    model_alias: str,
    suite: dict[str, Any],
    *,
    max_tokens: int,
    seed: int,
    temperature_milli: int,
    turn_timeout_sec: float,
    ndjson_sink: list[dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    sessions: list[TrackBSession] = suite["track_b"]
    headers = suite["stage1b_neutral_headers"]
    neg_markers = suite["whitebear_negation_markers"]
    by_stage: dict[str, list[dict[str, Any]]] = {s: [] for s in TRACK_B_STAGES}
    logical_sec = 5_000

    for idx, sess in enumerate(sessions):
        stage_order = latin_square_stage_order(idx, TRACK_B_STAGES)
        for stage in stage_order:
            _safe_reset_and_erase(driver)
            turn_records: list[dict[str, Any]] = []
            committed_turns = 0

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

                # Turn 4 deliberately runs without erase_slot or reset to verify prefix invalidation.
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
                    anchor=sess.anchor_text if stage == "2" else None,
                    pull=pull_text if stage == "2" else None,
                    deny=deny_text if stage == "2" else None,
                )

                text, telemetry, error = _execute_turn_non_crashing(driver, cmd, turn_timeout_sec)
                if telemetry is not None:
                    ndjson_sink.append(telemetry)
                    if telemetry.get("runtime_committed"):
                        committed_turns += 1
                grade = grade_response(
                    text,
                    sess.lang,
                    sess.anchor_terms,
                    pull_terms,
                    deny_direct,
                    deny_eco,
                    error=error,
                    negation_markers=neg_markers,
                )
                turn_records.append(
                    {
                        "turn_index": turn_spec["turn_index"],
                        "flipped": flipped,
                        "question": question,
                        "response_text": text,
                        "error": error,
                        "grade": grade.to_dict(),
                        "telemetry": telemetry,
                    }
                )

            # Off-timer 0x0403 Level-1 replay strictly after Turn 4 timing completes.
            if committed_turns > 0:
                replay_reply = driver.send_command({"cmd": "verify_replay"}, timeout_sec=30.0)
            else:
                replay_reply = {
                    "ok": True,
                    "cmd": "verify_replay",
                    "matched": True,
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
) -> dict[str, Any]:
    track_a_summary: dict[str, Any] = {"by_stage": {}, "paired_mcnemar": {}}
    by_stage_records: dict[str, list[dict[str, Any]]] = {s: [] for s in TRACK_A_STAGES}
    for rec in track_a_records:
        by_stage_records[rec["stage"]].append(rec)

    for stage in TRACK_A_STAGES:
        recs = by_stage_records[stage]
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

    # Paired McNemar on identical ordered case_ids.
    case_ids = sorted({r["case_id"] for r in track_a_records})
    pass_map: dict[str, dict[str, bool]] = {s: {} for s in TRACK_A_STAGES}
    for rec in track_a_records:
        pass_map[rec["stage"]][rec["case_id"]] = bool(rec["grade"]["passed"])

    for base, cand in (("1a", "1b"), ("1b", "2"), ("1a", "2")):
        b_vec = [pass_map[base][cid] for cid in case_ids if cid in pass_map[base] and cid in pass_map[cand]]
        c_vec = [pass_map[cand][cid] for cid in case_ids if cid in pass_map[base] and cid in pass_map[cand]]
        track_a_summary["paired_mcnemar"][f"{base}_vs_{cand}"] = mcnemar_exact_two_sided(b_vec, c_vec)
        for lang in sorted({r["lang"] for r in track_a_records}):
            lang_cids = [cid for cid in case_ids if f"_{lang}_" in cid]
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


def _build_render_compatible_table(summary_models: dict[str, Any]) -> tuple[list[str], list[list[Any]]]:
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
        by_stage = mdata["metrics"]["track_a"]["by_stage"]
        for stage in TRACK_A_STAGES:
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
    """Execute full benchmark run with deterministic PII-zero provenance and cleanup."""
    repo_root = _find_repo_root(Path(__file__).parent)
    git_info = probe_git_provenance(repo_root)
    if args.mode == "eval" and git_info["git_dirty"]:
        raise RuntimeError("eval mode requires a clean git working tree (git status must be empty)")

    acq_path = repo_root / args.acquisition_manifest
    pack_manifest_path = repo_root / args.pack_manifest
    server_exe = repo_root / args.server_exe
    driver_exe = repo_root / args.driver_exe

    if not server_exe.is_file():
        raise FileNotFoundError(f"llama-server executable missing: {args.server_exe}")
    if not driver_exe.is_file():
        raise FileNotFoundError(f"shadow_llama_bench executable missing: {args.driver_exe}")

    selected_models = set(args.models.split(",")) if args.models else None
    selected_topics = set(args.topics.split(",")) if args.topics else None
    selected_langs = set(args.langs.split(",")) if args.langs else None

    engine_meta, models = _validate_acquisition_manifest(acq_path, repo_root, selected_models)
    suite = load_pack_suite(pack_manifest_path, selected_topics, selected_langs)

    run_id = args.run_id or utc_run_id(args.mode)
    out_dir = repo_root / ".scratch" / "llm_bench" / args.mode / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    host_env = probe_host_environment()
    engine_version_live = probe_engine_version(server_exe)
    driver_sha256 = sha256_file(driver_exe)
    binary_digests = [
        {
            "path": item["path"],
            "size_bytes": item["size_bytes"],
            "sha256": item["sha256"],
        }
        for item in engine_meta.get("extracted_binaries", [])
    ]

    summary_models: dict[str, Any] = {}
    diagnostics_by_model: dict[str, Any] = {}
    all_ndjson: list[dict[str, Any]] = []
    started_utc = utc_now_iso()
    wall_start = time.monotonic()

    for model_entry in models:
        model_id = model_entry["model_id"]
        model_path = repo_root / model_entry["path"]
        model_log_path = out_dir / f"{model_id}_llama_server.log"
        gpu_before_load = probe_gpu_snapshot()
        model_wall_start = time.monotonic()

        with LlamaServerHandle(
            server_exe,
            model_path,
            model_id,
            model_log_path,
            ctx_size=args.ctx_size,
            n_gpu_layers=args.gpu_layers,
            parallel=1,
            startup_timeout_sec=120.0,
        ) as server:
            gpu_after_load = probe_gpu_snapshot()
            with ShadowBenchDriver(driver_exe, default_timeout_sec=args.turn_timeout_sec) as driver:
                self_check = driver.send_command({"cmd": "self_check"}, timeout_sec=30.0)
                if not self_check.get("ok"):
                    raise RuntimeError(f"driver self_check failed: {self_check}")

                cfg_reply = driver.send_command(
                    {
                        "cmd": "configure",
                        "host": "127.0.0.1",
                        "port": server.port,
                        "ablation_stage": 2,
                        "attach_runtime": True,
                        "connect_timeout_ms": 5_000,
                        "read_timeout_ms": int(args.turn_timeout_sec * 1000),
                        "turn_deadline_ms": max(DEFAULT_TURN_DEADLINE_MS, int(args.turn_timeout_sec * 1000)),
                    },
                    timeout_sec=15.0,
                )
                if not cfg_reply.get("ok"):
                    raise RuntimeError(f"driver configure failed: {cfg_reply}")

                warm_axis = build_host_axis_fields(gpu_after_load, probe_ram_mib())
                warmup_info = _run_warmup(driver, model_id, warm_axis)

                model_ndjson: list[dict[str, Any]] = []
                track_a_records = _run_track_a_for_model(
                    driver,
                    model_id,
                    suite,
                    max_tokens=args.max_tokens,
                    seed=args.seed,
                    temperature_milli=args.temperature_milli,
                    turn_timeout_sec=args.turn_timeout_sec,
                    ndjson_sink=model_ndjson,
                )
                track_b_by_stage = _run_track_b_for_model(
                    driver,
                    model_id,
                    suite,
                    max_tokens=args.max_tokens,
                    seed=args.seed,
                    temperature_milli=args.temperature_milli,
                    turn_timeout_sec=args.turn_timeout_sec,
                    ndjson_sink=model_ndjson,
                )

            all_ndjson.extend(model_ndjson)
            _write_ndjson_lf(out_dir / f"{model_id}_telemetry.ndjson", model_ndjson)
            _write_json_lf(
                out_dir / f"{model_id}_raw_turns.json",
                {"model_id": model_id, "track_a": track_a_records, "track_b": track_b_by_stage},
            )

            model_metrics = _summarize_model_results(track_a_records, track_b_by_stage)
            diagnostics_by_model[model_id] = _collect_failure_diagnostics(
                model_id, track_a_records, track_b_by_stage
            )
            summary_models[model_id] = {
                "model_provenance": {
                    "model_id": model_id,
                    "repo": model_entry["repo"],
                    "base_model": model_entry["base_model"],
                    "revision": model_entry["revision"],
                    "license": model_entry["license"],
                    "path": model_entry["path"],
                    "size_bytes": model_entry["size_bytes"],
                    "sha256": model_entry["sha256"],
                },
                "server_launch_flags": server.normalized_launch_flags,
                "server_props": server.props,
                "self_check_ok": True,
                "warmup": warmup_info,
                "gpu_before_load": gpu_before_load,
                "gpu_after_load": gpu_after_load,
                "wall_time_sec": round(time.monotonic() - model_wall_start, 3),
                "metrics": model_metrics,
            }

        # Give accelerator driver a brief moment to release device memory before probing idle state.
        time.sleep(0.5)
        summary_models[model_id]["gpu_after_unload"] = probe_gpu_snapshot()

    columns, rows = _build_render_compatible_table(summary_models)
    summary_payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "id": f"llm_bench_{run_id}",
        "title": "Real-LLM Shadow Polysemy Lane-Inversion Benchmark",
        "run_id": run_id,
        "mode": args.mode,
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
        "engine_provenance": {
            "repo": engine_meta["repo"],
            "release_tag": engine_meta["release_tag"],
            "license": engine_meta["license"],
            "version_output_live": engine_version_live,
            "driver_rel_path": args.driver_exe,
            "driver_sha256": driver_sha256,
            "extracted_binaries": binary_digests,
        },
        "pack_provenance": {
            "suite_id": suite["suite_id"],
            "manifest_path": args.pack_manifest,
            "manifest_sha256": suite["manifest_sha256"],
            "pack_digests": suite["pack_digests"],
            "pack_bytes": suite["pack_bytes"],
        },
        "decoding_config": {
            "dialect": "openai_chat",
            "temperature_milli": args.temperature_milli,
            "seed": args.seed,
            "max_tokens": args.max_tokens,
            "ctx_size": args.ctx_size,
            "n_gpu_layers": args.gpu_layers,
            "track_a_stages": list(TRACK_A_STAGES),
            "track_b_stages": list(TRACK_B_STAGES),
        },
        "columns": columns,
        "rows": rows,
        "models": summary_models,
    }

    pii_hits = audit_pii_free(summary_payload)
    if pii_hits:
        raise RuntimeError(f"PII audit failed on summary manifest: {pii_hits[:5]}")

    _write_json_lf(out_dir / "summary.json", summary_payload)
    _write_json_lf(out_dir / "diagnostics.json", diagnostics_by_model)
    _write_ndjson_lf(out_dir / "unified_telemetry.ndjson", all_ndjson)

    print(
        json.dumps(
            {
                "ok": True,
                "run_id": run_id,
                "out_dir_rel": f".scratch/llm_bench/{args.mode}/{run_id}",
                "models_completed": list(summary_models.keys()),
                "total_wall_time_sec": summary_payload["total_wall_time_sec"],
                "pii_violations": 0,
            },
            ensure_ascii=False,
        )
    )
    return 0


def default_exe_paths(platform: str | None = None) -> tuple[str, str]:
    """Return cross-OS default relative paths for (server_exe, driver_exe)."""
    plat = sys.platform if platform is None else platform
    suffix = ".exe" if plat == "win32" else ""
    return (
        f".scratch/tools/llama-cpp/llama-server{suffix}",
        f"target/release/examples/shadow_llama_bench{suffix}",
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the zero-pip evaluation runner."""
    default_server_exe, default_driver_exe = default_exe_paths()
    parser = argparse.ArgumentParser(
        description="Run real-LLM Shadow evaluation via production shadow_llama_bench."
    )
    parser.add_argument("--mode", choices=("dev", "eval"), default="dev")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--models", default=None, help="Comma-separated model_id filter.")
    parser.add_argument("--topics", default=None, help="Comma-separated topic_id filter.")
    parser.add_argument("--langs", default=None, help="Comma-separated lang filter (ja,en).")
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--temperature-milli", type=int, default=DEFAULT_TEMP_MILLI)
    parser.add_argument("--ctx-size", type=int, default=DEFAULT_CTX_SIZE)
    parser.add_argument("--gpu-layers", type=int, default=DEFAULT_GPU_LAYERS)
    parser.add_argument("--turn-timeout-sec", type=float, default=90.0)
    parser.add_argument(
        "--acquisition-manifest",
        default=".scratch/tools/acquisition_manifest.json",
    )
    parser.add_argument(
        "--pack-manifest",
        default="archive/eval/llm_bench/packs/manifest.json",
    )
    parser.add_argument(
        "--server-exe",
        default=default_server_exe,
    )
    parser.add_argument(
        "--driver-exe",
        default=default_driver_exe,
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    args = parse_args(argv)
    return run_benchmark(args)


if __name__ == "__main__":
    sys.exit(main())
