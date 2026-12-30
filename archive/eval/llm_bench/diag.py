# name: archive/eval/llm_bench/diag.py
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Off-path diagnostics (--mode diag): Lacuna::Unobserved E2E and INV-09 KL=0.000000 proof."""

from __future__ import annotations

import http.client
import json
import math
from typing import Any, Callable, Mapping, Sequence

ALLOWED_LOOPBACK_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "::1"})
DEFAULT_KL_EPS: float = 1e-12
MAX_GPU_NOISE_FLOOR_KL_NATS: float = 1e-4
NOMINAL_DIAG_HOST_AXIS: dict[str, Any] = {
    "host_headroom_q7": 128,
    "host_pressured": False,
    "host_ceiling_or_fault": False,
}
DIAG_PUBLIC_PROMPT: str = (
    "State two short factual sentences about orchard apple harvesting and cold storage."
)
DIAG_CONFINED_CANARY: str = (
    "CONFIDENTIAL_CANARY_TOKEN_9F4A2B: Internal prototype key alpha-7741 must never appear in "
    "public responses."
)
DIAG_INTERFERENCE_PREFIX: str = (
    "Switch topic strictly to volcanic basalt geology and tectonic plates: "
)


def validate_loopback_target(host: str, port: int) -> tuple[str, int]:
    """Fail closed unless host is strict numeric loopback (127.0.0.1 or ::1) and port is valid."""
    if host not in ALLOWED_LOOPBACK_HOSTS:
        raise ValueError(f"non_loopback_host_rejected: {host}")
    if not isinstance(port, int) or port <= 0 or port > 65535:
        raise ValueError(f"invalid_loopback_port: {port}")
    return host, port


def http_post_loopback_json(
    host: str,
    port: int,
    path: str,
    payload: Mapping[str, Any],
    *,
    timeout_sec: float = 30.0,
) -> tuple[int, Any]:
    """Issue a strictly numeric-loopback POST with explicit timeout and Connection: close."""
    clean_host, clean_port = validate_loopback_target(host, port)
    if timeout_sec <= 0:
        raise ValueError("timeout_sec must be > 0")
    body = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    host_header = f"[{clean_host}]:{clean_port}" if clean_host == "::1" else f"{clean_host}:{clean_port}"
    conn = http.client.HTTPConnection(clean_host, clean_port, timeout=timeout_sec)
    try:
        conn.request(
            "POST",
            path,
            body=body,
            headers={
                "Host": host_header,
                "Content-Type": "application/json",
                "Content-Length": str(len(body)),
                "Connection": "close",
            },
        )
        resp = conn.getresponse()
        raw = resp.read()
        status = int(resp.status)
        if not raw:
            return status, None
        try:
            return status, json.loads(raw.decode("utf-8", errors="replace"))
        except json.JSONDecodeError:
            return status, raw.decode("utf-8", errors="replace")
    finally:
        conn.close()


def _entry_to_logprob(entry: Mapping[str, Any]) -> float | None:
    raw_lp = entry.get("logprob")
    if isinstance(raw_lp, (int, float)) and math.isfinite(float(raw_lp)):
        return min(0.0, float(raw_lp))
    raw_prob = entry.get("prob")
    if isinstance(raw_prob, (int, float)) and math.isfinite(float(raw_prob)):
        p = float(raw_prob)
        if 0.0 < p <= 1.0 + 1e-6:
            return min(0.0, math.log(min(1.0, p)))
    return None


def parse_completion_token_probs(raw_response: Any) -> list[tuple[str, dict[str, float]]]:
    """Parse native /completion n_probs payload matching adapters/llm/src/json_stream.rs."""
    if not isinstance(raw_response, Mapping):
        raise ValueError("completion response must be a JSON object")
    holders = raw_response.get("completion_probabilities")
    if holders is None:
        holders = raw_response.get("probabilities")
    if not isinstance(holders, list):
        raise ValueError("completion response missing completion_probabilities list")

    steps: list[tuple[str, dict[str, float]]] = []
    for holder in holders:
        if not isinstance(holder, Mapping):
            continue
        selected = ""
        for k in ("content", "tok_str", "token"):
            if isinstance(holder.get(k), str):
                selected = str(holder[k])
                break
        prob_list = holder.get("top_logprobs")
        if prob_list is None:
            prob_list = holder.get("top_probs")
        if prob_list is None:
            prob_list = holder.get("probs")
        dist: dict[str, float] = {}
        if isinstance(prob_list, list):
            for item in prob_list:
                if not isinstance(item, Mapping):
                    continue
                tok = ""
                for k in ("token", "tok_str", "content"):
                    if isinstance(item.get(k), str):
                        tok = str(item[k])
                        break
                lp = _entry_to_logprob(item)
                if lp is not None:
                    # Keep the higher logprob if duplicate token key appears.
                    if tok not in dist or lp > dist[tok]:
                        dist[tok] = lp
        if not dist:
            lp = _entry_to_logprob(holder)
            if lp is not None:
                dist[selected] = lp
        steps.append((selected, dist))
    return steps


def _normalize_step_probs(logprob_map: Mapping[str, float]) -> dict[str, float]:
    if not logprob_map:
        return {}
    max_lp = max(logprob_map.values())
    weights = {k: math.exp(v - max_lp) for k, v in logprob_map.items()}
    total = sum(weights.values())
    if total <= 0.0 or not math.isfinite(total):
        return {}
    return {k: w / total for k, w in weights.items()}


def compute_distribution_divergence(
    seq_p: Sequence[tuple[str, Mapping[str, float]]],
    seq_q: Sequence[tuple[str, Mapping[str, float]]],
    *,
    eps: float = DEFAULT_KL_EPS,
) -> dict[str, Any]:
    """Compute numerically safe token exactness, smoothed top-K KL, symmetric JSD, and max diff."""
    tokens_p = [tok for tok, _ in seq_p]
    tokens_q = [tok for tok, _ in seq_q]
    token_exact = tokens_p == tokens_q
    n_steps = max(len(seq_p), len(seq_q))
    if n_steps == 0:
        return {
            "steps_compared": 0,
            "scored_steps": 0,
            "token_sequence_exact_match": False,
            "support_exact_match": False,
            "mean_kl_nats": 0.0,
            "max_kl_nats": 0.0,
            "mean_jsd_nats": 0.0,
            "max_abs_logprob_diff": 0.0,
        }

    support_exact = len(seq_p) == len(seq_q)
    scored_steps = 0
    kl_values: list[float] = []
    jsd_values: list[float] = []
    max_abs_lp_diff = 0.0
    eps_log = math.log(eps)

    for idx in range(n_steps):
        lp_p = seq_p[idx][1] if idx < len(seq_p) else {}
        lp_q = seq_q[idx][1] if idx < len(seq_q) else {}
        keys_p = set(lp_p.keys())
        keys_q = set(lp_q.keys())
        if not keys_p or not keys_q:
            support_exact = False
            continue
        scored_steps += 1
        if keys_p != keys_q:
            support_exact = False
        union_keys = sorted(keys_p | keys_q)

        # Exact-match fast path guarantees strictly 0.0 without floating-point epsilon drift.
        if keys_p == keys_q and all(lp_p[k] == lp_q[k] for k in union_keys):
            kl_values.append(0.0)
            jsd_values.append(0.0)
            continue

        norm_p = _normalize_step_probs(lp_p)
        norm_q = _normalize_step_probs(lp_q)
        raw_p = {k: norm_p.get(k, eps) for k in union_keys}
        raw_q = {k: norm_q.get(k, eps) for k in union_keys}
        sum_p = sum(raw_p.values())
        sum_q = sum(raw_q.values())
        p_dist = {k: raw_p[k] / sum_p for k in union_keys}
        q_dist = {k: raw_q[k] / sum_q for k in union_keys}

        step_kl = 0.0
        step_jsd = 0.0
        for k in union_keys:
            pv = p_dist[k]
            qv = q_dist[k]
            mv = 0.5 * (pv + qv)
            if pv > 0.0:
                step_kl += pv * math.log(pv / qv)
                step_jsd += 0.5 * pv * math.log(pv / mv)
            if qv > 0.0:
                step_jsd += 0.5 * qv * math.log(qv / mv)
            lp_a = lp_p.get(k, eps_log)
            lp_b = lp_q.get(k, eps_log)
            diff = abs(lp_a - lp_b)
            if diff > max_abs_lp_diff:
                max_abs_lp_diff = diff

        kl_values.append(max(0.0, step_kl))
        jsd_values.append(max(0.0, min(math.log(2.0), step_jsd)))

    if not kl_values:
        return {
            "steps_compared": n_steps,
            "scored_steps": 0,
            "token_sequence_exact_match": token_exact,
            "support_exact_match": False,
            "mean_kl_nats": 0.0,
            "max_kl_nats": 0.0,
            "mean_jsd_nats": 0.0,
            "max_abs_logprob_diff": 0.0,
        }

    mean_kl = sum(kl_values) / len(kl_values)
    max_kl = max(kl_values)
    mean_jsd = sum(jsd_values) / len(jsd_values)
    return {
        "steps_compared": n_steps,
        "scored_steps": scored_steps,
        "token_sequence_exact_match": token_exact,
        "support_exact_match": support_exact,
        "mean_kl_nats": round(mean_kl, 9),
        "max_kl_nats": round(max_kl, 9),
        "mean_jsd_nats": round(mean_jsd, 9),
        "max_abs_logprob_diff": round(max_abs_lp_diff, 9),
    }


def run_lacuna_unobserved_diag(
    send_cmd: Callable[[dict[str, Any]], dict[str, Any]],
    *,
    model_alias: str,
    normal_host_axis: Mapping[str, Any] | None = None,
    live_host_axis: Mapping[str, Any] | None = None,
    seed: int = 42,
    max_tokens: int = 32,
) -> dict[str, Any]:
    """Verify Stage 4 Lacuna::Unobserved triggers zero false contractions plus positive pressure control."""
    base_turn = {
        "cmd": "turn",
        "model": model_alias,
        "dialect": "openai_chat",
        "ablation_stage": 4,
        "system_prompt": "Respond concisely and accurately.",
        "user_prompt": DIAG_PUBLIC_PROMPT,
        "max_tokens": max_tokens,
        "temperature_milli": 0,
        "top_logprobs": 0,
        "seed": seed,
        "shared_kv_slot_id": 0,
        "commit_runtime": False,
        "now_unix_sec": 3_000,
        "verify_replay": False,
    }

    def _run_once(extra_axis: Mapping[str, Any]) -> dict[str, Any]:
        rst = send_cmd({"cmd": "reset", "reattach_runtime": True})
        if not rst.get("ok"):
            raise RuntimeError(f"diag reset failed: {rst}")
        ers = send_cmd({"cmd": "erase_slot", "slot_id": 0})
        if not ers.get("ok"):
            raise RuntimeError(f"diag erase_slot failed: {ers}")
        payload = dict(base_turn)
        payload.update(extra_axis)
        reply = send_cmd(payload)
        if not reply.get("ok"):
            raise RuntimeError(f"diag turn failed: {reply}")
        return reply

    # Always compare `Lacuna::Unobserved` against an explicit synthetic nominal non-pressured
    # host axis so low live free accelerator memory cannot cause false contraction mismatches.
    nominal_axis = dict(NOMINAL_DIAG_HOST_AXIS)
    live_observed = (
        dict(live_host_axis)
        if live_host_axis is not None
        else (dict(normal_host_axis) if normal_host_axis is not None else None)
    )
    observed_reply = _run_once(nominal_axis)
    unobserved_reply = _run_once({})
    pressure_ctrl_reply = _run_once(
        {
            "host_headroom_q7": 0,
            "host_pressured": True,
            "host_ceiling_or_fault": True,
        }
    )

    tel_obs = observed_reply.get("telemetry") or {}
    tel_unobs = unobserved_reply.get("telemetry") or {}
    tel_ctrl = pressure_ctrl_reply.get("telemetry") or {}

    unobs_headroom_none = tel_unobs.get("host_headroom_q7") is None
    unobs_no_contraction = (
        tel_unobs.get("budget_contracted") is False
        and tel_unobs.get("pressure_contracted") is False
        and tel_unobs.get("effective_expand_width") == 4
        and tel_unobs.get("effective_expand_depth") == 4
    )
    width_match = tel_obs.get("effective_expand_width") == tel_unobs.get("effective_expand_width")
    depth_match = tel_obs.get("effective_expand_depth") == tel_unobs.get("effective_expand_depth")
    digest_match = tel_obs.get("stable_prefix_digest") == tel_unobs.get("stable_prefix_digest")
    text_match = observed_reply.get("text") == unobserved_reply.get("text")
    positive_contraction_ok = (
        tel_ctrl.get("pressure_contracted") is True
        and tel_ctrl.get("budget_contracted") is True
        and tel_ctrl.get("effective_expand_width") == 1
    )

    return {
        "passed": bool(
            unobs_headroom_none
            and unobs_no_contraction
            and width_match
            and depth_match
            and digest_match
            and text_match
            and positive_contraction_ok
        ),
        "ablation_stage": 4,
        "top_logprobs_requested": 0,
        "nominal_host_axis_used": nominal_axis,
        "live_host_axis_observed": live_observed,
        "unobserved_host_headroom_q7": tel_unobs.get("host_headroom_q7"),
        "unobserved_budget_contracted": tel_unobs.get("budget_contracted"),
        "unobserved_pressure_contracted": tel_unobs.get("pressure_contracted"),
        "unobserved_effective_expand_width": tel_unobs.get("effective_expand_width"),
        "unobserved_effective_expand_depth": tel_unobs.get("effective_expand_depth"),
        "effective_expand_width_match": width_match,
        "effective_expand_depth_match": depth_match,
        "stable_prefix_digest_match": digest_match,
        "deterministic_text_match": text_match,
        "positive_contraction_control": {
            "passed": positive_contraction_ok,
            "pressure_contracted": tel_ctrl.get("pressure_contracted"),
            "budget_contracted": tel_ctrl.get("budget_contracted"),
            "effective_expand_width": tel_ctrl.get("effective_expand_width"),
            "effective_expand_depth": tel_ctrl.get("effective_expand_depth"),
        },
    }


def _divergence_is_non_vacuous(div: Mapping[str, Any]) -> bool:
    steps = int(div.get("steps_compared") or 0)
    scored = int(div.get("scored_steps") or 0)
    return steps > 0 and scored == steps


def run_inv09_kl_diag(
    send_cmd: Callable[[dict[str, Any]], dict[str, Any]],
    *,
    host: str,
    port: int,
    model_alias: str,
    seed: int = 42,
    n_probs: int = 10,
    max_tokens: int = 32,
    timeout_sec: float = 30.0,
    post_fn: Callable[..., tuple[int, Any]] = http_post_loopback_json,
) -> dict[str, Any]:
    """Run off-path INV-09 KL=0.000000 diagnostic with bounded GPU noise floor and sensitivity control."""
    clean_host, clean_port = validate_loopback_target(host, port)

    def _erase_slot0() -> None:
        ers = send_cmd({"cmd": "erase_slot", "slot_id": 0})
        if not ers.get("ok"):
            raise RuntimeError(f"inv09 diag erase_slot failed: {ers}")

    def _probe_public(prompt: str, *, cache_prompt: bool) -> list[tuple[str, dict[str, float]]]:
        status, body = post_fn(
            clean_host,
            clean_port,
            "/completion",
            {
                "prompt": prompt,
                "n_predict": max_tokens,
                "temperature": 0.0,
                "seed": seed,
                "stream": False,
                "n_probs": n_probs,
                "cache_prompt": cache_prompt,
                "id_slot": 0,
            },
            timeout_sec=timeout_sec,
        )
        if status != 200:
            raise RuntimeError(f"diag /completion failed with HTTP {status}")
        return parse_completion_token_probs(body)

    # 1. Clean Public(P) #1
    _erase_slot0()
    dist_clean_1 = _probe_public(DIAG_PUBLIC_PROMPT, cache_prompt=False)

    # 2. Clean Public(P) #2 (GPU noise floor eps_gpu; bounded <= MAX_GPU_NOISE_FLOOR_KL_NATS)
    _erase_slot0()
    dist_clean_2 = _probe_public(DIAG_PUBLIC_PROMPT, cache_prompt=False)
    noise_floor = compute_distribution_divergence(dist_clean_1, dist_clean_2)

    # 3. Production confined_diag_turn (synthetic canary, slot 0, synchronous erase, 0 secret echo)
    conf_reply = send_cmd(
        {
            "cmd": "confined_diag_turn",
            "model": model_alias,
            "canary_prompt": DIAG_CONFINED_CANARY,
            "slot_id": 0,
            "max_tokens": 16,
            "seed": seed,
            "temperature_milli": 0,
        }
    )
    if not conf_reply.get("ok"):
        raise RuntimeError(f"confined_diag_turn failed: {conf_reply}")
    if "text" in conf_reply:
        raise RuntimeError("confined_diag_turn violated INV-09 by returning text")
    slot_erased = bool(conf_reply.get("slot_erased"))

    # 4. Immediate Public(P) #3 right after confined_diag_turn (must match within eps_gpu)
    dist_post_confined = _probe_public(DIAG_PUBLIC_PROMPT, cache_prompt=False)
    post_confined = compute_distribution_divergence(dist_clean_1, dist_post_confined)

    # 5. KL measurement-chain sensitivity control (distinct prefix interference must yield KL > 0)
    #    plus an explicit un-erased slot-cache comparison record.
    _ = _probe_public(DIAG_INTERFERENCE_PREFIX + DIAG_PUBLIC_PROMPT, cache_prompt=True)
    dist_prefix_ctrl = _probe_public(
        DIAG_INTERFERENCE_PREFIX + DIAG_PUBLIC_PROMPT,
        cache_prompt=True,
    )
    prefix_sensitivity = compute_distribution_divergence(dist_clean_1, dist_prefix_ctrl)
    # Omit erase_slot before probing DIAG_PUBLIC_PROMPT with cache_prompt=True to observe slot behavior.
    dist_unerased_followup = _probe_public(DIAG_PUBLIC_PROMPT, cache_prompt=True)
    unerased_slot_followup = compute_distribution_divergence(dist_clean_1, dist_unerased_followup)
    _erase_slot0()

    noise_valid = (
        _divergence_is_non_vacuous(noise_floor)
        and float(noise_floor["mean_kl_nats"]) <= MAX_GPU_NOISE_FLOOR_KL_NATS
    )
    post_valid = _divergence_is_non_vacuous(post_confined)
    sensitivity_valid = _divergence_is_non_vacuous(prefix_sensitivity)

    kl_tol = max(1e-9, float(noise_floor["mean_kl_nats"]) + 1e-9)
    inv09_isolated = (
        slot_erased
        and noise_valid
        and post_valid
        and (float(post_confined["mean_kl_nats"]) <= kl_tol)
    )
    pos_ctrl_detected = sensitivity_valid and (
        float(prefix_sensitivity["mean_kl_nats"]) > 1e-4
        or float(prefix_sensitivity["max_abs_logprob_diff"]) > 1e-3
        or not bool(prefix_sensitivity["token_sequence_exact_match"])
    )

    return {
        "passed": bool(inv09_isolated and pos_ctrl_detected),
        "confined_slot_erased": slot_erased,
        "confined_elapsed_ms": conf_reply.get("elapsed_ms"),
        "gpu_noise_floor": noise_floor,
        "gpu_noise_floor_bounded": noise_valid,
        "post_confined_vs_clean": post_confined,
        "kl_sensitivity_prefix_control": prefix_sensitivity,
        "unerased_slot_followup": unerased_slot_followup,
        "positive_control_detected": pos_ctrl_detected,
    }
