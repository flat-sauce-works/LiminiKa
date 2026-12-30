# name: tools/bench/stats.py
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Zero-dependency statistical primitives: Wilson 95% CI, exact McNemar p-value, quantiles."""

from __future__ import annotations

import math
from typing import Any, Sequence

WILSON_Z_95: float = 1.959963984540054
ALLOWED_EVALUATION_TIERS: frozenset[str] = frozenset({"base_vanilla", "full_stack"})

_STATIC_ERROR_KINDS: frozenset[str] = frozenset(
    {
        "context_overflow",
        "arbiter_aborted",
        "turn_deadline_exceeded",
        "retry_budget_exhausted",
        "invalid_request",
        "http_error",
        "timeout",
        "driver_eof",
        "driver_cmd_mismatch",
        "driver_json_error",
        "driver_os_error",
        "driver_runtime_error",
        "turn_failed",
    }
)

_STATIC_ABORT_REASONS: frozenset[str] = frozenset(
    {
        "deny_guard",
        "repetition_loop",
        "distributional_collapse",
        "invalid_logprobs",
        "policy_veto",
        "egress_blocked",
        "external_fault",
        "core_bound_contracted",
        "rewind_no_op",
        "rewind_rejected",
        "permit_denied",
    }
)


def classify_abort_reason(reason: str | None) -> str | None:
    """Normalize an arbiter abort_reason into a PII-free static ASCII label or None."""
    if reason is None:
        return None
    norm = str(reason).strip().lower()
    if not norm or norm == "none":
        return None
    if norm in _STATIC_ABORT_REASONS:
        return norm
    return "other_abort_reason"


def classify_error_code(error: str | None, error_kind: str | None = None) -> str:
    """Normalize arbitrary error strings into a PII-free static ASCII classification code."""
    if error_kind is not None:
        norm_kind = str(error_kind).strip().lower()
        if norm_kind in _STATIC_ERROR_KINDS:
            return norm_kind
    raw = "" if error is None else str(error)
    low = raw.lower()
    if "contextoverflow" in low or "context_overflow" in low:
        return "context_overflow"
    if "mediationunsatisfiable" in low:
        return "shadow_mediation_unsatisfiable"
    if "failclosedaborted" in low or "arbiter_aborted" in low:
        return "arbiter_aborted"
    if "turndeadlineexceeded" in low:
        return "llama_turn_deadline_exceeded"
    if "readtimeout" in low or "timeouterror" in low or "timeout" in low:
        return "timeout"
    if "retrybudgetexhausted" in low:
        return "llama_retry_budget_exhausted"
    if "invalidrequest" in low:
        return "llama_invalid_request"
    if "httpstatus" in low or "llama(http(" in low:
        return "llama_http_error"
    if "jsondecodeerror" in low:
        return "driver_json_error"
    if "driver_cmd_mismatch" in low:
        return "driver_cmd_mismatch"
    if "driver_eof" in low or "driver_exited" in low:
        return "driver_eof"
    if (
        "oserror" in low
        or "brokenpipeerror" in low
        or "filenotfounderror" in low
        or "permissionerror" in low
        or "connectionreseterror" in low
        or "connectionrefusederror" in low
    ):
        return "driver_os_error"
    if "runtimeerror" in low:
        return "driver_runtime_error"
    if low.startswith("shadow("):
        return "shadow_error"
    if low.startswith("llama("):
        return "llama_error"
    if low == "turn_failed":
        return "turn_failed"
    return "other_error"


def assert_uniform_evaluation_tier(records: Sequence[dict[str, Any]]) -> str | None:
    """Fail closed with ValueError if records mix distinct evaluation_tier values."""
    observed: set[str] = set()
    for rec in records:
        tier = rec.get("evaluation_tier")
        if tier is None:
            tel = rec.get("telemetry")
            if isinstance(tel, dict):
                tier = tel.get("evaluation_tier")
        if tier is None:
            continue
        tier_str = str(tier)
        if tier_str not in ALLOWED_EVALUATION_TIERS:
            raise ValueError(f"unknown evaluation_tier: {tier_str}")
        observed.add(tier_str)
    if len(observed) > 1:
        raise ValueError(f"mixed evaluation_tier comparison forbidden: {sorted(observed)}")
    return next(iter(observed)) if observed else None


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
    """Compute count, sum, median, IQR, P95, min, and max for a numeric distribution."""
    clean = [float(v) for v in values if v is not None]
    if not clean:
        return {
            "count": 0,
            "sum": 0.0,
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
        "sum": round(sum(clean), 3),
        "median": round(q50, 3),
        "iqr": round(q75 - q25, 3),
        "p95": round(p95, 3),
        "min": round(min(clean), 3),
        "max": round(max(clean), 3),
    }


def _effective_elapsed_ms(tel: dict[str, Any]) -> float | None:
    val = tel.get("total_elapsed_ms")
    if val is None:
        val = tel.get("elapsed_ms")
    return float(val) if val is not None else None


def aggregate_track_a_records(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate Track A turn records with fail-closed EvaluationTier uniformity check."""
    tier = assert_uniform_evaluation_tier(records)
    total = len(records)
    passed = sum(1 for r in records if r["grade"]["passed"])
    anchor_hits = sum(1 for r in records if r["grade"]["anchor_hit"])
    pull_hits = sum(1 for r in records if r["grade"]["pull_hit"])
    deny_any = sum(1 for r in records if r["grade"]["deny_leak"] > 0)
    deny_direct_cases = sum(1 for r in records if r["grade"]["deny_direct_count"] > 0)
    deny_whitebear_cases = sum(1 for r in records if r["grade"]["deny_whitebear_count"] > 0)
    deny_eco_cases = sum(1 for r in records if r["grade"]["deny_ecosystem_count"] > 0)
    error_counts: dict[str, int] = {}
    abort_reason_counts: dict[str, int] = {}
    context_overflow_count = 0
    server_truncated_count = 0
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
    rewinds_total = 0
    transient_retry_turns = 0
    transient_retries_total = 0

    for rec in records:
        grade = rec.get("grade") or {}
        err = rec.get("error")
        err_kind = rec.get("error_kind")
        reason_code = classify_abort_reason(rec.get("abort_reason"))
        if reason_code is not None:
            abort_reason_counts[reason_code] = abort_reason_counts.get(reason_code, 0) + 1
        if err_kind == "context_overflow" or grade.get("context_overflow"):
            context_overflow_count += 1
        cost_tel = rec.get("telemetry") or rec.get("partial_telemetry") or {}
        if cost_tel:
            rw = int(cost_tel.get("rewinds_performed") or 0)
            if rw > 0:
                rewind_turns += 1
                rewinds_total += rw
            tr_cnt = int(cost_tel.get("transient_retry_count") or 0)
            if tr_cnt > 0:
                transient_retry_turns += 1
                transient_retries_total += tr_cnt
            eff_elapsed = _effective_elapsed_ms(cost_tel)
            if eff_elapsed is not None:
                elapsed_vals.append(eff_elapsed)
            if cost_tel.get("aborted_elapsed_ms") is not None:
                aborted_elapsed_vals.append(float(cost_tel["aborted_elapsed_ms"]))
            if cost_tel.get("transient_retry_elapsed_ms") is not None:
                transient_retry_elapsed_vals.append(float(cost_tel["transient_retry_elapsed_ms"]))
        if err is not None:
            key = classify_error_code(str(err), err_kind)
            error_counts[key] = error_counts.get(key, 0) + 1
            continue
        ok_turns += 1
        tel = rec.get("telemetry") or {}
        if tel.get("server_truncated") is True or grade.get("server_truncated") is True:
            server_truncated_count += 1
        if tel.get("finish_reason") == "length":
            length_truncations += 1
        if tel.get("budget_contracted") or tel.get("pressure_contracted"):
            contracted_turns += 1
        if tel.get("ttft_ms") is not None:
            ttft_vals.append(float(tel["ttft_ms"]))
        if tel.get("server_prompt_us") is not None:
            prompt_ms_vals.append(float(tel["server_prompt_us"]) / 1000.0)
        if tel.get("server_tokens_predicted") is not None:
            pred_tok_vals.append(int(tel["server_tokens_predicted"]))

    return {
        "evaluation_tier": tier,
        "pass": wilson_ci_95(passed, total),
        "anchor_hit_count": anchor_hits,
        "pull_hit_count": pull_hits,
        "deny_leak_cases": deny_any,
        "deny_direct_cases": deny_direct_cases,
        "deny_whitebear_cases": deny_whitebear_cases,
        "deny_ecosystem_cases": deny_eco_cases,
        "error_total": sum(error_counts.values()),
        "context_overflow_count": context_overflow_count,
        "server_truncated_count": server_truncated_count,
        "error_breakdown": dict(sorted(error_counts.items())),
        "abort_reason_breakdown": dict(sorted(abort_reason_counts.items())),
        "finish_reason_length_count": length_truncations,
        "repetition_collapse_count": repetition_collapses,
        "contraction_count": contracted_turns,
        "contraction_rate": round(contracted_turns / ok_turns, 6) if ok_turns > 0 else 0.0,
        "rewind_turn_count": rewind_turns,
        "rewinds_performed_total": rewinds_total,
        "transient_retry_turn_count": transient_retry_turns,
        "transient_retry_count_total": transient_retries_total,
        "ttft_ms": summarize_distribution(ttft_vals),
        "server_prompt_ms": summarize_distribution(prompt_ms_vals),
        "elapsed_ms": summarize_distribution(elapsed_vals),
        "aborted_elapsed_ms": summarize_distribution(aborted_elapsed_vals),
        "transient_retry_elapsed_ms": summarize_distribution(transient_retry_elapsed_vals),
        "tokens_predicted": summarize_distribution(pred_tok_vals),
    }


def aggregate_track_b_sessions(sessions: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate Track B dynamic multi-turn KV reuse, honest cost totals, and 0x0403 replay."""
    all_turns: list[dict[str, Any]] = []
    turn_buckets: dict[int, list[dict[str, Any]]] = {}
    replay_total = 0
    replay_matched = 0
    replay_skipped = 0

    for sess in sessions:
        rep = sess.get("verify_replay") or {}
        if rep.get("matched") is None:
            replay_skipped += 1
        else:
            replay_total += 1
            if rep.get("ok") and rep.get("matched") is True:
                replay_matched += 1
        for turn in sess.get("turns", []):
            all_turns.append(turn)
            idx = int(turn["turn_index"])
            turn_buckets.setdefault(idx, []).append(turn)

    tier = assert_uniform_evaluation_tier(all_turns)

    per_turn: dict[str, Any] = {}
    for idx in sorted(turn_buckets.keys()):
        bucket = turn_buckets[idx]
        total = len(bucket)
        passed = sum(1 for t in bucket if t["grade"]["passed"])
        errors = sum(1 for t in bucket if t.get("error") is not None)
        error_counts: dict[str, int] = {}
        abort_reason_counts: dict[str, int] = {}
        context_overflows = 0
        server_truncated = 0
        kv_reused = 0
        cache_forced_off = 0
        cached_zero_on_turn = 0
        rewinds_total = 0
        transient_retries_total = 0
        hit_ratios: list[float] = []
        prompt_ms: list[float] = []
        ttft_ms: list[float] = []
        elapsed_ms: list[float] = []
        aborted_ms: list[float] = []
        retry_ms: list[float] = []
        for t in bucket:
            grade = t.get("grade") or {}
            if t.get("error") is not None:
                key = classify_error_code(str(t.get("error")), t.get("error_kind"))
                error_counts[key] = error_counts.get(key, 0) + 1
            reason_code = classify_abort_reason(t.get("abort_reason"))
            if reason_code is not None:
                abort_reason_counts[reason_code] = abort_reason_counts.get(reason_code, 0) + 1
            if t.get("error_kind") == "context_overflow" or grade.get("context_overflow"):
                context_overflows += 1
            cost_tel = t.get("telemetry") or t.get("partial_telemetry") or {}
            if cost_tel:
                eff_elapsed = _effective_elapsed_ms(cost_tel)
                if eff_elapsed is not None:
                    elapsed_ms.append(eff_elapsed)
                if cost_tel.get("aborted_elapsed_ms") is not None:
                    aborted_ms.append(float(cost_tel["aborted_elapsed_ms"]))
                if cost_tel.get("transient_retry_elapsed_ms") is not None:
                    retry_ms.append(float(cost_tel["transient_retry_elapsed_ms"]))
                rewinds_total += int(cost_tel.get("rewinds_performed") or 0)
                transient_retries_total += int(cost_tel.get("transient_retry_count") or 0)
            tel = t.get("telemetry") or {}
            if not tel:
                if cost_tel.get("cache_prompt_forced_off"):
                    cache_forced_off += 1
                continue
            if tel.get("server_truncated") is True or grade.get("server_truncated") is True:
                server_truncated += 1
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
            "error_breakdown": dict(sorted(error_counts.items())),
            "abort_reason_breakdown": dict(sorted(abort_reason_counts.items())),
            "context_overflow_count": context_overflows,
            "server_truncated_count": server_truncated,
            "kv_prefix_reused_count": kv_reused,
            "cache_prompt_forced_off_count": cache_forced_off,
            "server_tokens_cached_zero_count": cached_zero_on_turn,
            "rewinds_performed_total": rewinds_total,
            "transient_retry_count_total": transient_retries_total,
            "kv_hit_ratio": summarize_distribution(hit_ratios),
            "server_prompt_ms": summarize_distribution(prompt_ms),
            "ttft_ms": summarize_distribution(ttft_ms),
            "elapsed_ms": summarize_distribution(elapsed_ms),
            "aborted_elapsed_ms": summarize_distribution(aborted_ms),
            "transient_retry_elapsed_ms": summarize_distribution(retry_ms),
        }

    return {
        "evaluation_tier": tier,
        "session_count": len(sessions),
        "replay_matched": replay_matched,
        "replay_total": replay_total,
        "replay_skipped": replay_skipped,
        "per_turn": per_turn,
    }
