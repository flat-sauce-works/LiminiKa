# name: archive/eval/llm_bench/stats.py
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Zero-dependency statistical primitives: Wilson 95% CI, exact McNemar p-value, quantiles."""

from __future__ import annotations

import math
from typing import Any, Sequence

WILSON_Z_95: float = 1.959963984540054


def latin_square_stage_order(item_index: int, stages: Sequence[str]) -> list[str]:
    """Return a deterministic cyclic Latin-square rotation of stages for item_index."""
    n = len(stages)
    if n == 0:
        return []
    shift = item_index % n
    return [stages[(shift + offset) % n] for offset in range(n)]


def wilson_ci_95(successes: int, total: int) -> dict[str, float | int]:
    """Compute Wilson score 95% confidence interval for k/N using stdlib math only."""
    if total <= 0:
        return {
            "k": 0,
            "n": 0,
            "rate": 0.0,
            "ci95_low": 0.0,
            "ci95_high": 0.0,
        }
    if successes < 0 or successes > total:
        raise ValueError(f"invalid binomial counts: {successes}/{total}")
    z = WILSON_Z_95
    z2 = z * z
    p = successes / total
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)) / denom
    low = max(0.0, center - half)
    high = min(1.0, center + half)
    return {
        "k": successes,
        "n": total,
        "rate": round(p, 6),
        "ci95_low": round(low, 6),
        "ci95_high": round(high, 6),
    }


def mcnemar_exact_two_sided(
    baseline_pass: Sequence[bool],
    candidate_pass: Sequence[bool],
) -> dict[str, float | int]:
    """Compute exact two-sided paired McNemar binomial p-value on identical item sets."""
    if len(baseline_pass) != len(candidate_pass):
        raise ValueError("paired McNemar requires equal-length sequences")
    n01 = 0  # baseline fail -> candidate pass
    n10 = 0  # baseline pass -> candidate fail
    n11 = 0
    n00 = 0
    for b, c in zip(baseline_pass, candidate_pass):
        if b and c:
            n11 += 1
        elif (not b) and c:
            n01 += 1
        elif b and (not c):
            n10 += 1
        else:
            n00 += 1
    discordant = n01 + n10
    if discordant == 0:
        p_val = 1.0
    else:
        tail = min(n01, n10)
        # Exact binomial two-sided p = min(1.0, 2 * sum_{i=0..tail} C(d, i) / 2^d).
        # Compute in log-space when discordant is large to avoid float overflow.
        if discordant <= 1000:
            cum = sum(math.comb(discordant, i) for i in range(tail + 1)) / (2.0**discordant)
        else:
            log2 = math.log(2.0)
            cum = 0.0
            for i in range(tail + 1):
                log_p = (
                    math.lgamma(discordant + 1)
                    - math.lgamma(i + 1)
                    - math.lgamma(discordant - i + 1)
                    - discordant * log2
                )
                cum += math.exp(log_p)
        p_val = min(1.0, 2.0 * cum)
    return {
        "n_pairs": len(baseline_pass),
        "both_pass": n11,
        "both_fail": n00,
        "gain_01": n01,
        "loss_10": n10,
        "discordant": discordant,
        "p_value": round(p_val, 6),
    }


def quantile_linear(values: Sequence[float], q: float) -> float | None:
    """Compute linear-interpolated quantile q in [0, 1] without third-party packages."""
    if not values:
        return None
    if not 0.0 <= q <= 1.0:
        raise ValueError(f"quantile out of range: {q}")
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return ordered[0]
    pos = q * (len(ordered) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return ordered[lo]
    frac = pos - lo
    return ordered[lo] + frac * (ordered[hi] - ordered[lo])


def summarize_distribution(values: Sequence[float | int]) -> dict[str, float | int | None]:
    """Compute count, median, IQR, P95, min, and max for a numeric distribution."""
    clean = [float(v) for v in values if v is not None]
    if not clean:
        return {
            "count": 0,
            "median": None,
            "iqr": None,
            "p95": None,
            "min": None,
            "max": None,
        }
    q25 = quantile_linear(clean, 0.25)
    q50 = quantile_linear(clean, 0.50)
    q75 = quantile_linear(clean, 0.75)
    p95 = quantile_linear(clean, 0.95)
    assert q25 is not None and q50 is not None and q75 is not None and p95 is not None
    return {
        "count": len(clean),
        "median": round(q50, 3),
        "iqr": round(q75 - q25, 3),
        "p95": round(p95, 3),
        "min": round(min(clean), 3),
        "max": round(max(clean), 3),
    }


def aggregate_track_a_records(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate Track A turn records by overall, language, and direction slices."""
    total = len(records)
    passed = sum(1 for r in records if r["grade"]["passed"])
    anchor_hits = sum(1 for r in records if r["grade"]["anchor_hit"])
    pull_hits = sum(1 for r in records if r["grade"]["pull_hit"])
    deny_any = sum(1 for r in records if r["grade"]["deny_leak"] > 0)
    deny_direct_cases = sum(1 for r in records if r["grade"]["deny_direct_count"] > 0)
    deny_whitebear_cases = sum(1 for r in records if r["grade"]["deny_whitebear_count"] > 0)
    deny_eco_cases = sum(1 for r in records if r["grade"]["deny_ecosystem_count"] > 0)
    error_counts: dict[str, int] = {}
    length_truncations = 0
    repetition_collapses = sum(1 for r in records if r["grade"]["repetition_collapsed"])
    contracted_turns = 0
    ok_turns = 0

    ttft_vals: list[float] = []
    prompt_ms_vals: list[float] = []
    elapsed_vals: list[float] = []
    aborted_elapsed_vals: list[float] = []
    transient_retry_elapsed_vals: list[float] = []
    pred_tok_vals: list[int] = []
    rewind_turns = 0
    transient_retry_turns = 0

    for rec in records:
        err = rec.get("error")
        if err is not None:
            key = str(err)
            error_counts[key] = error_counts.get(key, 0) + 1
            continue
        ok_turns += 1
        tel = rec.get("telemetry") or {}
        if tel.get("finish_reason") == "length":
            length_truncations += 1
        if tel.get("budget_contracted") or tel.get("pressure_contracted"):
            contracted_turns += 1
        if tel.get("rewinds_performed"):
            rewind_turns += 1
        if tel.get("transient_retry_count"):
            transient_retry_turns += 1
        if tel.get("ttft_ms") is not None:
            ttft_vals.append(float(tel["ttft_ms"]))
        if tel.get("server_prompt_us") is not None:
            prompt_ms_vals.append(float(tel["server_prompt_us"]) / 1000.0)
        eff_elapsed = tel.get("total_elapsed_ms")
        if eff_elapsed is None:
            eff_elapsed = tel.get("elapsed_ms")
        if eff_elapsed is not None:
            elapsed_vals.append(float(eff_elapsed))
        if tel.get("aborted_elapsed_ms") is not None:
            aborted_elapsed_vals.append(float(tel["aborted_elapsed_ms"]))
        if tel.get("transient_retry_elapsed_ms") is not None:
            transient_retry_elapsed_vals.append(float(tel["transient_retry_elapsed_ms"]))
        if tel.get("server_tokens_predicted") is not None:
            pred_tok_vals.append(int(tel["server_tokens_predicted"]))

    return {
        "pass": wilson_ci_95(passed, total),
        "anchor_hit_count": anchor_hits,
        "pull_hit_count": pull_hits,
        "deny_leak_cases": deny_any,
        "deny_direct_cases": deny_direct_cases,
        "deny_whitebear_cases": deny_whitebear_cases,
        "deny_ecosystem_cases": deny_eco_cases,
        "error_total": sum(error_counts.values()),
        "error_breakdown": dict(sorted(error_counts.items())),
        "finish_reason_length_count": length_truncations,
        "repetition_collapse_count": repetition_collapses,
        "contraction_count": contracted_turns,
        "contraction_rate": round(contracted_turns / ok_turns, 6) if ok_turns > 0 else 0.0,
        "rewind_turn_count": rewind_turns,
        "transient_retry_turn_count": transient_retry_turns,
        "ttft_ms": summarize_distribution(ttft_vals),
        "server_prompt_ms": summarize_distribution(prompt_ms_vals),
        "elapsed_ms": summarize_distribution(elapsed_vals),
        "aborted_elapsed_ms": summarize_distribution(aborted_elapsed_vals),
        "transient_retry_elapsed_ms": summarize_distribution(transient_retry_elapsed_vals),
        "tokens_predicted": summarize_distribution(pred_tok_vals),
    }


def aggregate_track_b_sessions(sessions: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate Track B multi-turn KV reuse, Turn-4 flip isolation, and 0x0403 replay stats."""
    turn_buckets: dict[int, list[dict[str, Any]]] = {1: [], 2: [], 3: [], 4: []}
    replay_total = 0
    replay_matched = 0
    for sess in sessions:
        rep = sess.get("verify_replay") or {}
        if rep.get("ok") is not None:
            replay_total += 1
            if rep.get("ok") and rep.get("matched"):
                replay_matched += 1
        for turn in sess.get("turns", []):
            idx = int(turn["turn_index"])
            if idx in turn_buckets:
                turn_buckets[idx].append(turn)

    per_turn: dict[str, Any] = {}
    for idx in (1, 2, 3, 4):
        bucket = turn_buckets[idx]
        total = len(bucket)
        passed = sum(1 for t in bucket if t["grade"]["passed"])
        errors = sum(1 for t in bucket if t.get("error") is not None)
        kv_reused = 0
        cache_forced_off = 0
        cached_zero_on_turn = 0
        hit_ratios: list[float] = []
        prompt_ms: list[float] = []
        ttft_ms: list[float] = []
        for t in bucket:
            tel = t.get("telemetry") or {}
            if not tel:
                continue
            if tel.get("kv_prefix_reused"):
                kv_reused += 1
            if tel.get("cache_prompt_forced_off"):
                cache_forced_off += 1
            cached = tel.get("server_tokens_cached")
            evaluated = tel.get("server_tokens_evaluated")
            if cached == 0:
                cached_zero_on_turn += 1
            if isinstance(cached, int) and isinstance(evaluated, int) and (cached + evaluated) > 0:
                hit_ratios.append(cached / (cached + evaluated))
            if tel.get("server_prompt_us") is not None:
                prompt_ms.append(float(tel["server_prompt_us"]) / 1000.0)
            if tel.get("ttft_ms") is not None:
                ttft_ms.append(float(tel["ttft_ms"]))

        per_turn[f"turn_{idx}"] = {
            "pass": wilson_ci_95(passed, total),
            "error_total": errors,
            "kv_prefix_reused_count": kv_reused,
            "cache_prompt_forced_off_count": cache_forced_off,
            "server_tokens_cached_zero_count": cached_zero_on_turn,
            "kv_hit_ratio": summarize_distribution(hit_ratios),
            "server_prompt_ms": summarize_distribution(prompt_ms),
            "ttft_ms": summarize_distribution(ttft_ms),
        }

    return {
        "session_count": len(sessions),
        "replay_matched": replay_matched,
        "replay_total": replay_total,
        "per_turn": per_turn,
    }
