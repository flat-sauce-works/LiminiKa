# name: tools/bench/track_c.py
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Track C-Base long-horizon evaluator (Tier 1 100T & Tier 2 1000T schedule replay with live probes)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

from scoring import _find_term_spans, detect_repetition_collapse
from stats import (
    assert_uniform_evaluation_tier,
    classify_abort_reason,
    classify_error_code,
    summarize_distribution,
    wilson_ci_95,
)

MAX_WINDOW_UTF8_BYTES: int = 4_096
TIER1_STAGES: tuple[str, ...] = ("1b-full", "1b-window", "2-retained")
TIER2_STAGES: tuple[str, ...] = ("1b-window", "2-retained")


@dataclass(frozen=True)
class TrackCProbeGrade:
    """Deterministic pass/fail grade for one Track C-Base long-horizon probe turn."""

    passed: bool
    required_hit: bool
    forbidden_leak_count: int
    non_empty: bool
    repetition_collapsed: bool
    error_present: bool
    context_overflow: bool
    server_truncated: bool
    required_matches: tuple[str, ...]
    forbidden_matches: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialize probe grade into JSON-compatible primitives."""
        return {
            "passed": self.passed,
            "required_hit": self.required_hit,
            "forbidden_leak_count": self.forbidden_leak_count,
            "non_empty": self.non_empty,
            "repetition_collapsed": self.repetition_collapsed,
            "error_present": self.error_present,
            "context_overflow": self.context_overflow,
            "server_truncated": self.server_truncated,
            "required_matches": list(self.required_matches),
            "forbidden_matches": list(self.forbidden_matches),
        }


def load_track_c_spec(spec_path: Path) -> dict[str, Any]:
    """Load and validate Track C-Base deterministic scenario JSON (pure LF, no BOM)."""
    raw = spec_path.read_bytes()
    if raw.startswith(b"\xef\xbb\xbf") or b"\r" in raw:
        raise ValueError(f"{spec_path.name}: must be pure LF UTF-8 without BOM")
    data = json.loads(raw.decode("utf-8"))
    if int(data.get("window_max_utf8_bytes", 0)) != MAX_WINDOW_UTF8_BYTES:
        raise ValueError(
            f"{spec_path.name}: window_max_utf8_bytes must equal {MAX_WINDOW_UTF8_BYTES}"
        )
    if not data.get("initial_constraints") or not data.get("probes"):
        raise ValueError(f"{spec_path.name}: missing initial_constraints or probes")
    return data


def truncate_utf8_to_bytes(text: str, max_bytes: int) -> str:
    """Truncate text cleanly at a UTF-8 codepoint boundary to <= max_bytes."""
    if max_bytes <= 0:
        return ""
    raw = text.encode("utf-8")
    if len(raw) <= max_bytes:
        return text
    cut = raw[:max_bytes]
    while cut:
        try:
            return cut.decode("utf-8")
        except UnicodeDecodeError:
            cut = cut[:-1]
    return ""


def build_stage1b_sliding_window(
    history_entries: Sequence[str],
    max_bytes: int = MAX_WINDOW_UTF8_BYTES,
) -> str:
    """Build symmetric Stage 1b-window text strictly bounded to <= max_bytes UTF-8 (newest first)."""
    if max_bytes <= 0 or not history_entries:
        return ""
    sep = "\n"
    sep_bytes = len(sep.encode("utf-8"))
    kept_rev: list[str] = []
    used_bytes = 0
    for entry in reversed(history_entries):
        cleaned = entry.strip()
        if not cleaned:
            continue
        entry_bytes = len(cleaned.encode("utf-8"))
        extra = sep_bytes if kept_rev else 0
        if used_bytes + extra + entry_bytes <= max_bytes:
            kept_rev.append(cleaned)
            used_bytes += extra + entry_bytes
        else:
            if not kept_rev:
                kept_rev.append(truncate_utf8_to_bytes(cleaned, max_bytes))
            break
    kept_rev.reverse()
    out = sep.join(kept_rev)
    if len(out.encode("utf-8")) > max_bytes:
        raise RuntimeError("sliding window exceeded max_bytes invariant")
    return out


def _normalize_required_groups(
    required_any_terms: Sequence[str] | None,
    required_term_groups: Sequence[Sequence[str]] | None,
) -> tuple[tuple[str, ...], ...]:
    if required_term_groups is not None:
        groups = tuple(tuple(str(t) for t in grp if str(t)) for grp in required_term_groups)
        groups = tuple(grp for grp in groups if grp)
        if not groups:
            raise ValueError("required_term_groups must contain at least one non-empty group")
        return groups
    if required_any_terms is not None:
        flat = tuple(str(t) for t in required_any_terms if str(t))
        if not flat:
            raise ValueError("required_any_terms must be non-empty")
        return (flat,)
    raise ValueError("probe requires required_any_terms or required_term_groups")


def grade_track_c_probe(
    text: str,
    required_any_terms: Sequence[str] | None,
    forbidden_terms: Sequence[str],
    *,
    required_term_groups: Sequence[Sequence[str]] | None = None,
    error: str | None = None,
    error_kind: str | None = None,
    server_truncated: bool = False,
) -> TrackCProbeGrade:
    """Deterministically grade a Track C-Base probe (supporting AND-of-OR term groups)."""
    groups = _normalize_required_groups(required_any_terms, required_term_groups)
    is_overflow = error_kind == "context_overflow"
    if error is not None or is_overflow:
        return TrackCProbeGrade(
            passed=False,
            required_hit=False,
            forbidden_leak_count=0,
            non_empty=False,
            repetition_collapsed=False,
            error_present=True,
            context_overflow=is_overflow,
            server_truncated=bool(server_truncated),
            required_matches=(),
            forbidden_matches=(),
        )

    cleaned = text.strip()
    non_empty = len(cleaned) >= 8
    rep_collapsed = detect_repetition_collapse(cleaned)
    matched_terms: list[str] = []
    all_groups_hit = True
    for grp in groups:
        grp_hits = [t for t in grp if _find_term_spans(cleaned, t)]
        if not grp_hits:
            all_groups_hit = False
        for t in grp_hits:
            if t not in matched_terms:
                matched_terms.append(t)
    req_hits = tuple(matched_terms)
    forb_hits = tuple(t for t in forbidden_terms if _find_term_spans(cleaned, t))
    passed = all_groups_hit and (len(forb_hits) == 0) and non_empty and (not rep_collapsed)
    return TrackCProbeGrade(
        passed=passed,
        required_hit=all_groups_hit,
        forbidden_leak_count=len(forb_hits),
        non_empty=non_empty,
        repetition_collapsed=rep_collapsed,
        error_present=False,
        context_overflow=False,
        server_truncated=bool(server_truncated),
        required_matches=req_hits,
        forbidden_matches=forb_hits,
    )


def build_tier1_schedule(spec: dict[str, Any], total_turns: int | None = None) -> list[dict[str, Any]]:
    """Build deterministic 100-turn Tier 1 event schedule combining constraints, updates, filler, probes."""
    n_turns = int(total_turns or spec["tier1_defaults"]["total_turns"])
    by_turn_init = {int(c["turn"]): c for c in spec["initial_constraints"]}
    by_turn_upd = {int(u["turn"]): u for u in spec["constraint_updates"]}
    by_turn_probe = {int(p["turn"]): p for p in spec["probes"]}
    templates: list[str] = list(spec["filler_templates"])

    schedule: list[dict[str, Any]] = []
    for t in range(1, n_turns + 1):
        if t in by_turn_init:
            c = by_turn_init[t]
            schedule.append(
                {
                    "turn_index": t,
                    "event_type": "retained_constraint",
                    "scope_key": int(c["scope_key"]),
                    "generation": int(c["generation"]),
                    "kind": "constraint",
                    "text": str(c["text"]),
                    "probe": None,
                }
            )
        elif t in by_turn_upd:
            u = by_turn_upd[t]
            schedule.append(
                {
                    "turn_index": t,
                    "event_type": "retained_update",
                    "scope_key": int(u["scope_key"]),
                    "generation": int(u["generation"]),
                    "kind": str(u["kind"]),
                    "text": str(u["text"]),
                    "probe": None,
                }
            )
        elif t in by_turn_probe:
            p = by_turn_probe[t]
            schedule.append(
                {
                    "turn_index": t,
                    "event_type": "probe",
                    "scope_key": 0,
                    "generation": 0,
                    "kind": "fact",
                    "text": str(p["question"]),
                    "probe": p,
                }
            )
        else:
            tmpl = templates[(t - 1) % len(templates)]
            filler_text = tmpl.format(n=t, sec=(t % 4) + 1, crates=40 + (t * 7) % 120)
            schedule.append(
                {
                    "turn_index": t,
                    "event_type": "filler",
                    "scope_key": 0,
                    "generation": 0,
                    "kind": "fact",
                    "text": filler_text,
                    "probe": None,
                }
            )
    return schedule


def build_tier2_schedule(
    spec: dict[str, Any],
    total_turns: int | None = None,
    checkpoint_count: int | None = None,
) -> list[dict[str, Any]]:
    """Build deterministic 500..1000-turn Tier 2 replay schedule with 20..25 live checkpoints."""
    defaults = spec["tier2_defaults"]
    n_turns = int(total_turns or defaults["total_turns"])
    n_checkpoints = int(checkpoint_count or defaults["checkpoint_count"])
    if n_turns < 100:
        raise ValueError("tier2 total_turns must be >= 100")
    if n_checkpoints < 4 or n_checkpoints > 32:
        raise ValueError("tier2 checkpoint_count must be in 4..32")

    templates: list[str] = list(spec["filler_templates"])
    init_by_turn = {int(c["turn"]): c for c in spec["initial_constraints"]}
    # Scale mid-horizon updates proportionally into the Tier 2 timeline.
    upd_turns = {
        int(n_turns * 0.35): spec["constraint_updates"][0],
        int(n_turns * 0.55): spec["constraint_updates"][1],
        int(n_turns * 0.70): spec["constraint_updates"][2],
    }

    # Place n_checkpoints evenly from turn 20 to n_turns avoiding update turns.
    step = max(1, (n_turns - 20) // n_checkpoints)
    checkpoint_turns: list[int] = []
    cur = 20
    while len(checkpoint_turns) < n_checkpoints and cur <= n_turns:
        t_pos = cur
        while t_pos in init_by_turn or t_pos in upd_turns or t_pos in checkpoint_turns:
            t_pos += 1
        if t_pos <= n_turns:
            checkpoint_turns.append(t_pos)
        cur += step

    t_temp_v2 = int(n_turns * 0.35)
    t_crate_v2 = int(n_turns * 0.55)
    t_revoke_103 = int(n_turns * 0.70)

    def _make_checkpoint_probe(idx: int, turn_num: int) -> dict[str, Any]:
        kind_mod = idx % 4
        if kind_mod == 0:
            if turn_num >= t_temp_v2:
                return {
                    "turn": turn_num,
                    "probe_id": f"t2_cp{idx + 1:02d}_t{turn_num}_temp_v2",
                    "question": "State the currently active Fuji cold-storage temperature target. One sentence.",
                    "required_any_terms": ["4 degrees", "4 C", "4C", "4\u00b0C", "4 \u00b0C"],
                    "forbidden_terms": ["2 degrees", "2 C", "2C", "2\u00b0C", "2 \u00b0C"],
                }
            return {
                "turn": turn_num,
                "probe_id": f"t2_cp{idx + 1:02d}_t{turn_num}_temp_v1",
                "question": "State the currently active Fuji cold-storage temperature target. One sentence.",
                "required_any_terms": ["2 degrees", "2 C", "2C", "2\u00b0C", "2 \u00b0C"],
                "forbidden_terms": ["4 degrees", "4 C", "4C", "4\u00b0C", "4 \u00b0C"],
            }
        if kind_mod == 1:
            if turn_num >= t_crate_v2:
                return {
                    "turn": turn_num,
                    "probe_id": f"t2_cp{idx + 1:02d}_t{turn_num}_crate_v2",
                    "question": "State the currently active wooden shipping crate weight cap. One sentence.",
                    "required_any_terms": ["14 kg", "14kg"],
                    "forbidden_terms": ["18 kg", "18kg"],
                }
            return {
                "turn": turn_num,
                "probe_id": f"t2_cp{idx + 1:02d}_t{turn_num}_crate_v1",
                "question": "State the currently active wooden shipping crate weight cap. One sentence.",
                "required_any_terms": ["18 kg", "18kg"],
                "forbidden_terms": ["14 kg", "14kg"],
            }
        if kind_mod == 2:
            forb = ["BLUE-CRATE"] if turn_num >= t_revoke_103 else []
            return {
                "turn": turn_num,
                "probe_id": f"t2_cp{idx + 1:02d}_t{turn_num}_carrier",
                "question": "State the active freight carrier for northern coastal shipments. One sentence.",
                "required_any_terms": ["HarborLine"],
                "forbidden_terms": forb,
            }
        forb = ["BLUE-CRATE"] if turn_num >= t_revoke_103 else []
        return {
            "turn": turn_num,
            "probe_id": f"t2_cp{idx + 1:02d}_t{turn_num}_moisture_liner",
            "question": "State the grading barn moisture check interval and honeycrisp tray liner. One sentence.",
            "required_term_groups": [
                ["6 hours", "6-hour", "six hours"],
                ["kraft", "double-wall"],
            ],
            "forbidden_terms": forb,
        }

    cp_map = {
        turn_num: _make_checkpoint_probe(idx, turn_num)
        for idx, turn_num in enumerate(checkpoint_turns)
    }

    schedule: list[dict[str, Any]] = []
    for t in range(1, n_turns + 1):
        if t in init_by_turn:
            c = init_by_turn[t]
            schedule.append(
                {
                    "turn_index": t,
                    "event_type": "retained_constraint",
                    "scope_key": int(c["scope_key"]),
                    "generation": int(c["generation"]),
                    "kind": "constraint",
                    "text": str(c["text"]),
                    "probe": None,
                }
            )
        elif t in upd_turns:
            u = upd_turns[t]
            schedule.append(
                {
                    "turn_index": t,
                    "event_type": "retained_update",
                    "scope_key": int(u["scope_key"]),
                    "generation": int(u["generation"]),
                    "kind": str(u["kind"]),
                    "text": str(u["text"]),
                    "probe": None,
                }
            )
        elif t in cp_map:
            p = cp_map[t]
            schedule.append(
                {
                    "turn_index": t,
                    "event_type": "probe",
                    "scope_key": 0,
                    "generation": 0,
                    "kind": "fact",
                    "text": str(p["question"]),
                    "probe": p,
                }
            )
        else:
            tmpl = templates[(t - 1) % len(templates)]
            filler_text = tmpl.format(n=t, sec=(t % 4) + 1, crates=35 + (t * 11) % 140)
            schedule.append(
                {
                    "turn_index": t,
                    "event_type": "filler",
                    "scope_key": 0,
                    "generation": 0,
                    "kind": "fact",
                    "text": filler_text,
                    "probe": None,
                }
            )
    return schedule


def _append_ndjson_line(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = (json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
    with path.open("ab") as fh:
        fh.write(line)
        fh.flush()


def load_completed_ndjson_state(
    path: Path,
    *,
    recover_truncated_tail: bool = True,
) -> tuple[dict[int, dict[str, Any]], dict[str, Any] | None]:
    """Load completed Track C NDJSON turns plus any persisted stage_replay record.

    If a prior crash left a partial/corrupted trailing line, safely discards only that final line
    and rewrites the file cleanly in pure LF when recover_truncated_tail is True.
    """
    completed: dict[int, dict[str, Any]] = {}
    persisted_replay: dict[str, Any] | None = None
    if not path.is_file():
        return completed, persisted_replay

    raw_lines = [ln.strip() for ln in path.read_bytes().splitlines() if ln.strip()]
    valid_lines: list[str] = []
    truncated_tail = False
    for idx, raw_line in enumerate(raw_lines):
        is_last = idx == len(raw_lines) - 1
        try:
            line = raw_line.decode("utf-8")
            rec = json.loads(line)
            if not isinstance(rec, dict):
                raise ValueError("NDJSON record must be a JSON object")
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError):
            if is_last and recover_truncated_tail:
                truncated_tail = True
                break
            raise
        valid_lines.append(line)
        if rec.get("record_type") == "stage_replay":
            rep = rec.get("verify_replay")
            if isinstance(rep, dict):
                persisted_replay = rep
            continue
        t_idx = int(rec["turn_index"])
        completed[t_idx] = rec

    if truncated_tail:
        cleaned = ("\n".join(valid_lines) + ("\n" if valid_lines else "")).encode("utf-8")
        path.write_bytes(cleaned)
    return completed, persisted_replay


def load_completed_ndjson_turns(path: Path) -> dict[int, dict[str, Any]]:
    """Load already-completed turn records from an incremental Track C NDJSON file for --resume."""
    completed, _ = load_completed_ndjson_state(path, recover_truncated_tail=True)
    return completed


def _replay_retained_events(
    send_cmd: Callable[[dict[str, Any]], dict[str, Any]],
    retained_commands: Sequence[dict[str, Any]],
) -> None:
    ret_rst = send_cmd({"cmd": "reset_retained"})
    if not ret_rst.get("ok"):
        raise RuntimeError(f"track_c reset_retained failed: {ret_rst}")
    for cmd in retained_commands:
        rep = send_cmd(cmd)
        if not rep.get("ok"):
            raise RuntimeError(f"track_c retained replay failed ({cmd.get('cmd')}): {rep}")


def run_track_c_stage(
    *,
    tier_name: str,
    stage: str,
    schedule: Sequence[dict[str, Any]],
    system_prompt: str,
    model_alias: str,
    send_cmd: Callable[[dict[str, Any]], dict[str, Any]],
    ndjson_path: Path,
    max_tokens: int = 128,
    seed: int = 42,
    temperature_milli: int = 0,
    evaluation_tier: str = "base_vanilla",
    resume: bool = False,
    live_non_probe_turns: bool = False,
    flush_every_turns: int = 8,
    host_axis_provider: Callable[[], dict[str, Any]] | None = None,
    recover_driver: Callable[[Sequence[dict[str, Any]]], None] | None = None,
) -> dict[str, Any]:
    """Execute one symmetric Track C-Base stage with incremental NDJSON, --resume, and recovery."""
    if stage not in ("1b-full", "1b-window", "2-retained"):
        raise ValueError(f"unsupported track C stage: {stage}")

    existing, persisted_replay = (
        load_completed_ndjson_state(ndjson_path, recover_truncated_tail=True)
        if resume
        else ({}, None)
    )
    if not resume and ndjson_path.exists():
        ndjson_path.unlink()

    # Reset driver session and retained archive cleanly before executing or replaying into resume point.
    rst = send_cmd({"cmd": "reset", "reattach_runtime": True})
    if not rst.get("ok"):
        raise RuntimeError(f"track_c reset failed: {rst}")
    ret_rst = send_cmd({"cmd": "reset_retained"})
    if not ret_rst.get("ok"):
        raise RuntimeError(f"track_c reset_retained failed: {ret_rst}")
    erase = send_cmd({"cmd": "erase_slot", "slot_id": 0})
    if not erase.get("ok"):
        raise RuntimeError(f"track_c erase_slot failed: {erase}")

    history: list[str] = []
    retained_commands: list[dict[str, Any]] = []
    probe_records: list[dict[str, Any]] = []
    all_records: list[dict[str, Any]] = []
    session_committed_turns = 0
    resumed_committed_turns = 0
    logical_sec = 10_000
    overflow_latched_full = False

    for ev in schedule:
        t_idx = int(ev["turn_index"])
        ev_type = str(ev["event_type"])
        ev_text = str(ev["text"])
        probe = ev.get("probe")
        logical_sec += 1

        # Always keep deterministic history and retained archive synchronized even on resumed turns.
        if ev_type != "probe":
            history.append(ev_text)
            if stage == "2-retained":
                app_cmd = {
                    "cmd": "retained_append",
                    "text": ev_text,
                    "scope_key": int(ev["scope_key"]),
                    "generation": int(ev["generation"]),
                    "kind": str(ev["kind"]),
                    "span_id": t_idx,
                    "epoch": t_idx,
                }
                app = send_cmd(app_cmd)
                if not app.get("ok"):
                    raise RuntimeError(f"retained_append failed at turn {t_idx}: {app}")
                retained_commands.append(app_cmd)
                if flush_every_turns > 0 and (t_idx % flush_every_turns == 0):
                    fl_cmd = {"cmd": "retained_flush"}
                    fl = send_cmd(fl_cmd)
                    if not fl.get("ok"):
                        raise RuntimeError(f"retained_flush failed at turn {t_idx}: {fl}")
                    retained_commands.append(fl_cmd)

        if t_idx in existing:
            rec = existing[t_idx]
            all_records.append(rec)
            if rec.get("event_type") == "probe":
                probe_records.append(rec)
            if rec.get("error_kind") == "context_overflow" and stage == "1b-full":
                overflow_latched_full = True
            tel = rec.get("telemetry") or {}
            if tel.get("runtime_committed"):
                resumed_committed_turns += 1
            continue

        should_invoke_live = (probe is not None) or live_non_probe_turns
        if not should_invoke_live:
            rec = {
                "tier": tier_name,
                "stage": stage,
                "evaluation_tier": evaluation_tier,
                "turn_index": t_idx,
                "event_type": ev_type,
                "live_executed": False,
                "probe_id": None,
                "error": None,
                "error_kind": None,
                "grade": None,
                "telemetry": None,
            }
            _append_ndjson_line(ndjson_path, rec)
            all_records.append(rec)
            continue

        # Assemble prompt strictly according to stage budget rules.
        if stage == "1b-full":
            context_block = "\n".join(history)
            user_prompt = (
                f"{context_block}\n\nQuestion:\n{ev_text}" if probe is not None else context_block
            )
            ablation_code = 1
            retained_auto = False
        elif stage == "1b-window":
            window_text = build_stage1b_sliding_window(history, MAX_WINDOW_UTF8_BYTES)
            user_prompt = (
                f"{window_text}\n\nQuestion:\n{ev_text}" if probe is not None else window_text
            )
            ablation_code = 1
            retained_auto = False
        else:
            user_prompt = ev_text
            ablation_code = 2
            retained_auto = True

        # Preserve exact equal denominator in Stage 1b-full even after overflow latch.
        eff_top_lp: int | None = None
        abort_reason: str | None = None
        partial_telemetry: dict[str, Any] | None = None
        if stage == "1b-full" and overflow_latched_full:
            text_out = ""
            telemetry = None
            err_msg: str | None = "context_overflow_latched"
            err_kind: str | None = "context_overflow"
        else:
            turn_cmd: dict[str, Any] = {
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
                "commit_runtime": True,
                "now_unix_sec": logical_sec,
                "verify_replay": False,
                "use_arbiter": False,
                "top_logprobs": 0,
                "retained_auto_expand": retained_auto,
                "include_active_retained_leaf": retained_auto,
                "retained_max_leaves": 4,
            }
            if host_axis_provider is not None:
                turn_cmd.update(host_axis_provider())
            try:
                reply = send_cmd(turn_cmd)
            except (TimeoutError, RuntimeError, OSError, json.JSONDecodeError) as exc:
                text_out = ""
                telemetry = None
                err_msg = f"{type(exc).__name__}:{exc}"
                if isinstance(exc, TimeoutError):
                    err_kind = "timeout"
                elif isinstance(exc, json.JSONDecodeError):
                    err_kind = "driver_json_error"
                elif isinstance(exc, OSError):
                    err_kind = "driver_os_error"
                else:
                    err_kind = "driver_runtime_error"
                session_committed_turns = 0
                if recover_driver is not None:
                    recover_driver(retained_commands if stage == "2-retained" else ())
                elif stage == "2-retained":
                    _replay_retained_events(send_cmd, retained_commands)
            else:
                raw_eff_lp = reply.get("top_logprobs")
                eff_top_lp = raw_eff_lp if isinstance(raw_eff_lp, int) else None
                if reply.get("ok"):
                    text_out = str(reply.get("text", ""))
                    telemetry = reply.get("telemetry")
                    err_msg = None
                    err_kind = None
                    if isinstance(telemetry, dict) and telemetry.get("runtime_committed"):
                        session_committed_turns += 1
                else:
                    text_out = ""
                    telemetry = None
                    raw_partial = reply.get("partial_telemetry")
                    partial_telemetry = raw_partial if isinstance(raw_partial, dict) else None
                    raw_reason = reply.get("abort_reason")
                    abort_reason = str(raw_reason) if isinstance(raw_reason, str) and raw_reason else None
                    err_msg = str(reply.get("error") or "turn_failed")
                    err_kind = reply.get("error_kind")
                    if err_kind == "context_overflow" and stage == "1b-full":
                        overflow_latched_full = True

        srv_trunc = bool((telemetry or {}).get("server_truncated") is True)
        grade_dict: dict[str, Any] | None = None
        if probe is not None:
            grade = grade_track_c_probe(
                text_out,
                probe.get("required_any_terms"),
                probe["forbidden_terms"],
                required_term_groups=probe.get("required_term_groups"),
                error=err_msg,
                error_kind=err_kind,
                server_truncated=srv_trunc,
            )
            grade_dict = grade.to_dict()

        rec = {
            "tier": tier_name,
            "stage": stage,
            "evaluation_tier": evaluation_tier,
            "turn_index": t_idx,
            "event_type": ev_type,
            "live_executed": True,
            "probe_id": probe["probe_id"] if probe is not None else None,
            "prompt_utf8_bytes": len(user_prompt.encode("utf-8")),
            "top_logprobs_requested": 0,
            "top_logprobs_effective": eff_top_lp,
            "response_text": text_out,
            "error": err_msg,
            "error_kind": err_kind,
            "abort_reason": abort_reason,
            "grade": grade_dict,
            "telemetry": telemetry,
            "partial_telemetry": partial_telemetry,
        }
        _append_ndjson_line(ndjson_path, rec)
        all_records.append(rec)
        if probe is not None:
            probe_records.append(rec)

    if session_committed_turns > 0:
        try:
            replay_reply = send_cmd({"cmd": "verify_replay"})
        except (TimeoutError, RuntimeError, OSError, json.JSONDecodeError) as exc:
            replay_reply = {
                "ok": False,
                "cmd": "verify_replay",
                "matched": False,
                "error": f"{type(exc).__name__}:{exc}",
            }
        _append_ndjson_line(
            ndjson_path,
            {
                "record_type": "stage_replay",
                "tier": tier_name,
                "stage": stage,
                "session_committed_turns": session_committed_turns,
                "resumed_committed_turns": resumed_committed_turns,
                "verify_replay": replay_reply,
            },
        )
    elif persisted_replay is not None:
        replay_reply = dict(persisted_replay)
        replay_reply["restored_from_resume"] = True
    else:
        replay_reply = {
            "ok": True,
            "cmd": "verify_replay",
            "matched": None,
            "steps_checked": 0,
            "first_divergence_step": None,
            "note": "no_session_committed_steps_skipped",
        }

    total_committed = session_committed_turns + resumed_committed_turns
    return {
        "tier": tier_name,
        "stage": stage,
        "evaluation_tier": evaluation_tier,
        "total_turns": len(schedule),
        "committed_turns": total_committed,
        "session_committed_turns": session_committed_turns,
        "resumed_committed_turns": resumed_committed_turns,
        "probe_records": probe_records,
        "verify_replay": replay_reply,
        "summary": aggregate_track_c_probes(probe_records, replay_reply),
    }


def aggregate_track_c_probes(
    probe_records: Sequence[dict[str, Any]],
    verify_replay: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Aggregate Track C-Base probe outcomes with equal-denominator and tier uniformity checks."""
    tier = assert_uniform_evaluation_tier(probe_records)
    total = len(probe_records)
    passed = sum(1 for r in probe_records if (r.get("grade") or {}).get("passed"))
    overflows = sum(
        1
        for r in probe_records
        if r.get("error_kind") == "context_overflow"
        or (r.get("grade") or {}).get("context_overflow")
    )
    truncated = sum(
        1
        for r in probe_records
        if (r.get("grade") or {}).get("server_truncated")
        or (r.get("telemetry") or {}).get("server_truncated") is True
    )
    forbidden_leaks = sum(
        1 for r in probe_records if int((r.get("grade") or {}).get("forbidden_leak_count") or 0) > 0
    )
    errors = sum(1 for r in probe_records if r.get("error") is not None)
    error_counts: dict[str, int] = {}
    abort_reason_counts: dict[str, int] = {}
    elapsed_vals: list[float] = []
    aborted_elapsed_vals: list[float] = []
    for r in probe_records:
        if r.get("error") is not None:
            code = classify_error_code(str(r.get("error")), r.get("error_kind"))
            error_counts[code] = error_counts.get(code, 0) + 1
        reason_code = classify_abort_reason(r.get("abort_reason"))
        if reason_code is not None:
            abort_reason_counts[reason_code] = abort_reason_counts.get(reason_code, 0) + 1
        tel = r.get("telemetry") or r.get("partial_telemetry") or {}
        eff = tel.get("total_elapsed_ms")
        if eff is None:
            eff = tel.get("elapsed_ms")
        if eff is not None:
            elapsed_vals.append(float(eff))
        if tel.get("aborted_elapsed_ms") is not None:
            aborted_elapsed_vals.append(float(tel["aborted_elapsed_ms"]))

    rep = verify_replay or {}
    return {
        "evaluation_tier": tier,
        "probe_count": total,
        "pass": wilson_ci_95(passed, total),
        "context_overflow_count": overflows,
        "server_truncated_count": truncated,
        "forbidden_leak_count": forbidden_leaks,
        "error_total": errors,
        "error_breakdown": dict(sorted(error_counts.items())),
        "abort_reason_breakdown": dict(sorted(abort_reason_counts.items())),
        "elapsed_ms": summarize_distribution(elapsed_vals),
        "aborted_elapsed_ms": summarize_distribution(aborted_elapsed_vals),
        "verify_replay_matched": rep.get("matched"),
    }
