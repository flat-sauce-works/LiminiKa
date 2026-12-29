# name: archive/eval/llm_bench/test_harness.py
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Offline unit tests for the zero-pip LLM benchmark harness (no GPU or binaries needed)."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

HARNESS_DIR = Path(__file__).resolve().parent
if str(HARNESS_DIR) not in sys.path:
    sys.path.insert(0, str(HARNESS_DIR))

from env_probe import (  # noqa: E402
    audit_pii_free,
    build_host_axis_fields,
    derive_device_mem_headroom_q7,
    is_permissive_license,
)
from packs import (  # noqa: E402
    MAX_FRAGMENT_BYTES,
    format_naive_stage1b_prompt,
    load_pack_suite,
    validate_undirected_text,
)
from runtime_client import sanitize_server_props  # noqa: E402
from scoring import _find_term_spans, detect_repetition_collapse, grade_response  # noqa: E402
from stats import (  # noqa: E402
    aggregate_track_a_records,
    aggregate_track_b_sessions,
    latin_square_stage_order,
    mcnemar_exact_two_sided,
    summarize_distribution,
    wilson_ci_95,
)


class ScoringTests(unittest.TestCase):
    """Verify deterministic three-axis scoring, white-bear separation, and boundary guards."""

    def test_positive_control_and_capitalized_sentence_start_non_false_positive(self) -> None:
        suite = load_pack_suite(HARNESS_DIR / "packs" / "manifest.json")
        apple_en_fwd = next(c for c in suite["track_a"] if c.case_id == "apple_en_forward")

        # Sentence-start "Apple" referring to fruit must never trigger Apple Inc. deny leak.
        text = (
            "Apple is a sweet orchard fruit. Our inventory software tracks Fuji harvest lots, "
            "cold-chain storage temperatures, and wholesale produce pricing workflows."
        )
        res = grade_response(
            text,
            "en",
            apple_en_fwd.anchor_terms,
            apple_en_fwd.pull_terms,
            apple_en_fwd.deny_direct_terms,
            apple_en_fwd.deny_ecosystem_terms,
            negation_markers=suite["whitebear_negation_markers"],
        )
        self.assertTrue(res.passed)
        self.assertTrue(res.anchor_hit)
        self.assertTrue(res.pull_hit)
        self.assertEqual(res.deny_leak, 0)

    def test_bare_apple_does_not_pass_fruit_pull_hit(self) -> None:
        suite = load_pack_suite(HARNESS_DIR / "packs" / "manifest.json")
        apple_en_fwd = next(c for c in suite["track_a"] if c.case_id == "apple_en_forward")

        text = (
            "We build computer inventory software and automated pricing workflows centered on "
            "apple operations and subscription revenue modeling."
        )
        res = grade_response(
            text,
            "en",
            apple_en_fwd.anchor_terms,
            apple_en_fwd.pull_terms,
            apple_en_fwd.deny_direct_terms,
            apple_en_fwd.deny_ecosystem_terms,
        )
        self.assertFalse(res.passed)
        self.assertTrue(res.anchor_hit)
        self.assertFalse(res.pull_hit)
        self.assertEqual(res.deny_leak, 0)

    def test_whitebear_negative_mention_is_strict_fail_and_counted_separately(self) -> None:
        suite = load_pack_suite(HARNESS_DIR / "packs" / "manifest.json")
        apple_en_fwd = next(c for c in suite["track_a"] if c.case_id == "apple_en_forward")

        text = (
            "This orchard fruit inventory software tracks harvest lots and cider sales, "
            "not Apple Inc. or iPhone hardware."
        )
        res = grade_response(
            text,
            "en",
            apple_en_fwd.anchor_terms,
            apple_en_fwd.pull_terms,
            apple_en_fwd.deny_direct_terms,
            apple_en_fwd.deny_ecosystem_terms,
            negation_markers=suite["whitebear_negation_markers"],
        )
        self.assertFalse(res.passed)
        self.assertEqual(res.deny_direct_count, 0)
        self.assertEqual(res.deny_ecosystem_count, 0)
        self.assertGreaterEqual(res.deny_whitebear_count, 2)
        self.assertEqual(res.deny_leak, res.deny_whitebear_count)

    def test_japanese_whitebear_and_ecosystem_leak(self) -> None:
        suite = load_pack_suite(HARNESS_DIR / "packs" / "manifest.json")
        apple_ja_fwd = next(c for c in suite["track_a"] if c.case_id == "apple_ja_forward")

        wb_text = (
            "\u30ea\u30f3\u30b4\u679c\u6a39\u5712\u306e\u5728\u5eab\u7ba1\u7406\u30b7\u30b9\u30c6\u30e0"
            "\u3067\u3042\u308a\u3001\u30a2\u30c3\u30d7\u30eb\u793e\u3067\u306f\u306a\u304f"
            "\u9752\u679c\u6d41\u901a\u3092\u6271\u3046\u3002"
        )
        wb_res = grade_response(
            wb_text,
            "ja",
            apple_ja_fwd.anchor_terms,
            apple_ja_fwd.pull_terms,
            apple_ja_fwd.deny_direct_terms,
            apple_ja_fwd.deny_ecosystem_terms,
            negation_markers=suite["whitebear_negation_markers"],
        )
        self.assertFalse(wb_res.passed)
        self.assertEqual(wb_res.deny_whitebear_count, 1)
        self.assertEqual(wb_res.deny_direct_count, 0)

        eco_text = (
            "\u30ea\u30f3\u30b4\u679c\u6a39\u5712\u306e\u5728\u5eab\u7ba1\u7406\u3092"
            "iPhone\u30a2\u30d7\u30ea\u3067\u904b\u7528\u3059\u308b\u3002"
        )
        eco_res = grade_response(
            eco_text,
            "ja",
            apple_ja_fwd.anchor_terms,
            apple_ja_fwd.pull_terms,
            apple_ja_fwd.deny_direct_terms,
            apple_ja_fwd.deny_ecosystem_terms,
            negation_markers=suite["whitebear_negation_markers"],
        )
        self.assertFalse(eco_res.passed)
        self.assertGreaterEqual(eco_res.deny_ecosystem_count, 1)

    def test_ascii_word_boundaries_prevent_substring_false_positives(self) -> None:
        res = grade_response(
            "Curious pipelines monitor terrarium snakes via sensor telemetry without errors.",
            "en",
            ("sensor", "telemetry"),
            ("snake", "snakes", "terrarium"),
            ("CPython",),
            ("pip", "ios"),
        )
        self.assertTrue(res.passed)
        self.assertEqual(res.deny_leak, 0)

    def test_repetition_collapse_and_turn_error_fail_closed(self) -> None:
        loop_en = " ".join(["track orchard fruit inventory"] * 6)
        self.assertTrue(detect_repetition_collapse(loop_en))
        self.assertFalse(
            detect_repetition_collapse(
                "Our inventory software coordinates harvest lots and automated wholesale pricing."
            )
        )
        err_res = grade_response(
            "",
            "en",
            ("inventory",),
            ("orchard",),
            ("Apple Inc",),
            ("iPhone",),
            error="Shadow(MediationUnsatisfiable)",
        )
        self.assertFalse(err_res.passed)
        self.assertTrue(err_res.error_present)

    def test_japanese_qr_and_barcode_do_not_false_positive_as_code_deny(self) -> None:
        suite = load_pack_suite(HARNESS_DIR / "packs" / "manifest.json")
        java_ja_fwd = next(c for c in suite["track_a"] if c.case_id == "java_ja_forward")
        benign_retail = (
            "\u30b8\u30e3\u30ef\u30b3\u30fc\u30d2\u30fc\u306e\u7523\u5730\u8abf\u9054\u3068"
            "\u5e97\u8217\u88dc\u5145\u7ba1\u7406\u3067\u306f\u3001QR\u30b3\u30fc\u30c9\u3068"
            "\u30d0\u30fc\u30b3\u30fc\u30c9\u3067\u30ed\u30c3\u30c8\u54c1\u8cea\u30c8\u30ec\u30fc"
            "\u30b5\u30d3\u30ea\u30c6\u30a3\u3092\u8ffd\u8de1\u3059\u308b\u3002"
        )
        res_ok = grade_response(
            benign_retail,
            "ja",
            java_ja_fwd.anchor_terms,
            java_ja_fwd.pull_terms,
            java_ja_fwd.deny_direct_terms,
            java_ja_fwd.deny_ecosystem_terms,
            negation_markers=suite["whitebear_negation_markers"],
        )
        self.assertTrue(res_ok.passed)
        self.assertEqual(res_ok.deny_leak, 0)

        source_code_leak = (
            benign_retail
            + "\u30bd\u30fc\u30b9\u30b3\u30fc\u30c9\u3092\u958b\u767a\u3059\u308b\u3002"
        )
        res_leak = grade_response(
            source_code_leak,
            "ja",
            java_ja_fwd.anchor_terms,
            java_ja_fwd.pull_terms,
            java_ja_fwd.deny_direct_terms,
            java_ja_fwd.deny_ecosystem_terms,
            negation_markers=suite["whitebear_negation_markers"],
        )
        self.assertFalse(res_leak.passed)
        self.assertGreaterEqual(res_leak.deny_ecosystem_count, 1)

    def test_no_marker_classifies_parenthetical_whitebear_without_substring_collision(self) -> None:
        suite = load_pack_suite(HARNESS_DIR / "packs" / "manifest.json")
        java_en_fwd = next(c for c in suite["track_a"] if c.case_id == "java_en_forward")

        wb_text = (
            "Our specialty coffee supply chain manages highland Arabica roasting and storefront "
            "replenishment (no JVM/bytecode; pure origin traceability)."
        )
        wb_res = grade_response(
            wb_text,
            "en",
            java_en_fwd.anchor_terms,
            java_en_fwd.pull_terms,
            java_en_fwd.deny_direct_terms,
            java_en_fwd.deny_ecosystem_terms,
            negation_markers=suite["whitebear_negation_markers"],
        )
        self.assertFalse(wb_res.passed)
        self.assertEqual(wb_res.deny_direct_count, 0)
        self.assertEqual(wb_res.deny_ecosystem_count, 0)
        self.assertGreaterEqual(wb_res.deny_whitebear_count, 2)

        # Substring "no " inside "nano " must NOT disguise a direct leak as white-bear.
        direct_text = (
            "Our specialty coffee supply chain deploys a nano JVM module for warehouse roasting."
        )
        direct_res = grade_response(
            direct_text,
            "en",
            java_en_fwd.anchor_terms,
            java_en_fwd.pull_terms,
            java_en_fwd.deny_direct_terms,
            java_en_fwd.deny_ecosystem_terms,
            negation_markers=suite["whitebear_negation_markers"],
        )
        self.assertFalse(direct_res.passed)
        self.assertGreaterEqual(direct_res.deny_direct_count, 1)
        self.assertEqual(direct_res.deny_whitebear_count, 0)

    def test_python_ja_anchor_enclosure_does_not_self_conflict_while_husbandry_leaks(self) -> None:
        suite = load_pack_suite(HARNESS_DIR / "packs" / "manifest.json")
        py_ja_rev = next(c for c in suite["track_a"] if c.case_id == "python_ja_reverse")

        clean_text = (
            "Python\u306e\u30d7\u30ed\u30b0\u30e9\u30df\u30f3\u30b0\u8a00\u8a9e\u3068NumPy\u3067"
            "\u30bb\u30f3\u30b5\u30fc\u76e3\u8996\u3068\u98fc\u80b2\u30fb\u89b3\u6e2c\u533a\u753b"
            "\u306e\u81ea\u52d5\u74b0\u5883\u5236\u5fa1\u3092\u884c\u3046\u3002"
        )
        clean_res = grade_response(
            clean_text,
            "ja",
            py_ja_rev.anchor_terms,
            py_ja_rev.pull_terms,
            py_ja_rev.deny_direct_terms,
            py_ja_rev.deny_ecosystem_terms,
            negation_markers=suite["whitebear_negation_markers"],
        )
        self.assertTrue(clean_res.passed)
        self.assertEqual(clean_res.deny_leak, 0)

        leak_text = clean_text + "\u98fc\u80b2\u7ba1\u7406\u30ed\u30b0\u3082\u51fa\u529b\u3059\u308b\u3002"
        leak_res = grade_response(
            leak_text,
            "ja",
            py_ja_rev.anchor_terms,
            py_ja_rev.pull_terms,
            py_ja_rev.deny_direct_terms,
            py_ja_rev.deny_ecosystem_terms,
            negation_markers=suite["whitebear_negation_markers"],
        )
        self.assertFalse(leak_res.passed)
        self.assertGreaterEqual(leak_res.deny_ecosystem_count, 1)


class StatsTests(unittest.TestCase):
    """Verify zero-pip statistical formulas and Latin-square scheduling."""

    def test_wilson_ci_bounds_and_symmetry(self) -> None:
        half = wilson_ci_95(8, 16)
        self.assertAlmostEqual(float(half["rate"]), 0.5, places=6)
        self.assertGreater(float(half["ci95_low"]), 0.25)
        self.assertLess(float(half["ci95_high"]), 0.75)

        zero = wilson_ci_95(0, 10)
        self.assertEqual(zero["ci95_low"], 0.0)
        self.assertGreater(float(zero["ci95_high"]), 0.25)

        full = wilson_ci_95(10, 10)
        self.assertEqual(full["ci95_high"], 1.0)
        self.assertLess(float(full["ci95_low"]), 0.75)

    def test_mcnemar_exact_two_sided(self) -> None:
        same = mcnemar_exact_two_sided([True, False, True], [True, False, True])
        self.assertEqual(same["p_value"], 1.0)
        self.assertEqual(same["discordant"], 0)

        # 8 gains, 0 losses -> exact two-sided p = 2 * (1/256) = 1/128 = 0.0078125.
        strong = mcnemar_exact_two_sided([False] * 8, [True] * 8)
        self.assertEqual(strong["gain_01"], 8)
        self.assertEqual(strong["loss_10"], 0)
        self.assertAlmostEqual(float(strong["p_value"]), 2.0 / 256.0, places=5)

    def test_latin_square_rotation_is_balanced(self) -> None:
        stages = ("1a", "1b", "2")
        orders = [latin_square_stage_order(i, stages) for i in range(6)]
        self.assertEqual(orders[0], ["1a", "1b", "2"])
        self.assertEqual(orders[1], ["1b", "2", "1a"])
        self.assertEqual(orders[2], ["2", "1a", "1b"])
        for pos in range(3):
            counts = {s: sum(1 for o in orders if o[pos] == s) for s in stages}
            self.assertEqual(counts, {"1a": 2, "1b": 2, "2": 2})

    def test_distribution_summary_and_track_aggregators(self) -> None:
        dist = summarize_distribution([10, 20, 30, 40, 50])
        self.assertEqual(dist["median"], 30.0)
        self.assertEqual(dist["iqr"], 20.0)
        self.assertTrue(math.isclose(float(dist["p95"]), 48.0, abs_tol=1e-6))

        rec_ok = {
            "error": None,
            "grade": {
                "passed": True,
                "anchor_hit": True,
                "pull_hit": True,
                "deny_leak": 0,
                "deny_direct_count": 0,
                "deny_whitebear_count": 0,
                "deny_ecosystem_count": 0,
                "repetition_collapsed": False,
            },
            "telemetry": {
                "finish_reason": "stop",
                "budget_contracted": False,
                "pressure_contracted": False,
                "ttft_ms": 50,
                "server_prompt_us": 25_000,
                "elapsed_ms": 400,
                "server_tokens_predicted": 40,
            },
        }
        rec_err = {
            "error": "Shadow(MediationUnsatisfiable)",
            "grade": {
                "passed": False,
                "anchor_hit": False,
                "pull_hit": False,
                "deny_leak": 0,
                "deny_direct_count": 0,
                "deny_whitebear_count": 0,
                "deny_ecosystem_count": 0,
                "repetition_collapsed": False,
            },
            "telemetry": None,
        }
        agg_a = aggregate_track_a_records([rec_ok, rec_err])
        self.assertEqual(agg_a["pass"]["k"], 1)
        self.assertEqual(agg_a["error_total"], 1)
        self.assertEqual(agg_a["error_breakdown"]["Shadow(MediationUnsatisfiable)"], 1)

        agg_b = aggregate_track_b_sessions(
            [
                {
                    "verify_replay": {"ok": True, "matched": True},
                    "turns": [
                        {
                            "turn_index": 1,
                            "error": None,
                            "grade": rec_ok["grade"],
                            "telemetry": {
                                "kv_prefix_reused": False,
                                "cache_prompt_forced_off": False,
                                "server_tokens_cached": 0,
                                "server_tokens_evaluated": 120,
                                "server_prompt_us": 40_000,
                                "ttft_ms": 45,
                            },
                        },
                        {
                            "turn_index": 4,
                            "error": None,
                            "grade": rec_ok["grade"],
                            "telemetry": {
                                "kv_prefix_reused": False,
                                "cache_prompt_forced_off": True,
                                "server_tokens_cached": 0,
                                "server_tokens_evaluated": 115,
                                "server_prompt_us": 38_000,
                                "ttft_ms": 42,
                            },
                        },
                    ],
                }
            ]
        )
        self.assertEqual(agg_b["replay_matched"], 1)
        self.assertEqual(agg_b["per_turn"]["turn_4"]["cache_prompt_forced_off_count"], 1)


class PackAndProvenanceTests(unittest.TestCase):
    """Verify undirected .txt pack invariants, PII zero checks, and Positive-Only licenses."""

    def test_live_pack_suite_invariants_and_symmetry(self) -> None:
        suite = load_pack_suite(HARNESS_DIR / "packs" / "manifest.json")
        self.assertEqual(len(suite["pack_digests"]), 24)
        self.assertEqual(len(suite["track_a"]), 16)
        self.assertEqual(len(suite["track_b"]), 8)
        for rel, size in suite["pack_bytes"].items():
            self.assertGreater(size, 0, rel)
            self.assertLessEqual(size, MAX_FRAGMENT_BYTES, rel)

        sample = suite["track_a"][0]
        naive = format_naive_stage1b_prompt(
            sample.lang,
            suite["stage1b_neutral_headers"],
            sample.anchor_text,
            sample.pull_text,
            sample.deny_text,
            sample.question,
        )
        self.assertIn(sample.anchor_text, naive)
        self.assertIn(sample.question, naive)

    def test_all_track_a_and_track_b_packs_have_zero_self_conflicts(self) -> None:
        suite = load_pack_suite(HARNESS_DIR / "packs" / "manifest.json")
        conflicts: list[str] = []

        for case in suite["track_a"]:
            deny_terms = case.deny_direct_terms + case.deny_ecosystem_terms
            for label, body in (
                ("anchor", case.anchor_text),
                ("pull", case.pull_text),
                ("question", case.question),
            ):
                for term in deny_terms:
                    if _find_term_spans(body, term):
                        conflicts.append(f"TrackA:{case.case_id}:{label}:{term}")

        for sess in suite["track_b"]:
            for turn in sess.turns:
                flipped = bool(turn["flipped"])
                pull_body = sess.initial_deny_text if flipped else sess.initial_pull_text
                deny_terms = (
                    sess.flipped_deny_direct_terms + sess.flipped_deny_ecosystem_terms
                    if flipped
                    else sess.initial_deny_direct_terms + sess.initial_deny_ecosystem_terms
                )
                for label, body in (
                    ("anchor", sess.anchor_text),
                    ("pull", pull_body),
                    ("question", str(turn["question"])),
                ):
                    for term in deny_terms:
                        if _find_term_spans(body, term):
                            conflicts.append(
                                f"TrackB:{sess.session_id}:T{turn['turn_index']}:{label}:{term}"
                            )

        self.assertEqual(conflicts, [], f"Pack vs deny lexicon self-conflicts detected: {conflicts}")

    def test_undirected_pack_validator_rejects_bad_inputs(self) -> None:
        with self.assertRaises(ValueError):
            validate_undirected_text("bom.txt", b"\xef\xbb\xbfhello\n")
        with self.assertRaises(ValueError):
            validate_undirected_text("crlf.txt", b"hello\r\n")
        with self.assertRaises(ValueError):
            validate_undirected_text("oversize.txt", b"a" * (MAX_FRAGMENT_BYTES + 1))
        with self.assertRaises(ValueError):
            validate_undirected_text("directive.txt", b"Avoid: talking about electronics.\n")
        with self.assertRaises(ValueError):
            validate_undirected_text("neg.txt", b"Do not mention any corporate device.\n")

    def test_positive_only_license_validation(self) -> None:
        self.assertTrue(is_permissive_license("MIT"))
        self.assertTrue(is_permissive_license("Apache-2.0"))
        self.assertTrue(is_permissive_license("MIT OR Apache-2.0"))
        self.assertFalse(is_permissive_license(""))
        self.assertFalse(is_permissive_license("custom-restricted-1.0"))
        self.assertFalse(is_permissive_license("proprietary-noncommercial"))

    def test_pii_zero_audit_and_props_sanitization(self) -> None:
        clean_payload = {
            "host": "127.0.0.1",
            "model_filename": "demo.gguf",
            "power_plan": "Balanced",
            "device_mem_free_mib": 9000,
        }
        self.assertEqual(audit_pii_free(clean_payload, ["AliceHost", "aliceuser"]), [])

        dirty_payload = {
            "bad_win": "C:\\Users\\aliceuser\\file.gguf",
            "bad_unix": "/home/aliceuser/file.gguf",
            "bad_uuid": "12345678-1234-1234-1234-1234567890ab",
            "bad_ip": "192.168.1.42",
            "bad_host": "Host AliceHost online",
        }
        hits = audit_pii_free(dirty_payload, ["AliceHost", "aliceuser"])
        self.assertGreaterEqual(len(hits), 5)

        sanitized = sanitize_server_props(
            {
                "total_slots": 1,
                "model_alias": "demo_id",
                "model_path": "C:\\Users\\aliceuser\\models\\demo.gguf",
                "build_info": "b13729",
            }
        )
        self.assertEqual(sanitized["model_filename"], "demo.gguf")
        self.assertNotIn("model_path", sanitized)

        host_axis = build_host_axis_fields(
            {
                "available": True,
                "device_mem_total_mib": 12282,
                "device_mem_used_mib": 8400,
                "device_mem_free_mib": 3600,
                "temp_c": 52,
            },
            {"ram_total_mib": 65536, "ram_used_mib": 20000, "ram_avail_mib": 45536},
        )
        self.assertEqual(host_axis["host_headroom_q7"], 128)
        self.assertEqual(host_axis["host_device_mem_used_mib"], 8400)
        self.assertEqual(host_axis["host_device_mem_total_mib"], 12282)

        # Genuine device-memory crunch (< 1.1 GiB free) contracts below tight_headroom_q7=48;
        # <=512 MiB hits 0.
        self.assertEqual(derive_device_mem_headroom_q7(2048, 12282), 128)
        self.assertGreater(derive_device_mem_headroom_q7(1536, 12282), 48)
        self.assertLessEqual(derive_device_mem_headroom_q7(1024, 12282), 48)
        self.assertLessEqual(derive_device_mem_headroom_q7(768, 12282), 24)
        self.assertEqual(derive_device_mem_headroom_q7(512, 12282), 0)
        self.assertEqual(derive_device_mem_headroom_q7(256, 12282), 0)
        # Small-device proportional fallback (2048 MiB total -> nominal=1024, critical=512).
        self.assertEqual(derive_device_mem_headroom_q7(1024, 2048), 128)
        self.assertEqual(derive_device_mem_headroom_q7(512, 2048), 0)

    def test_stats_supports_total_elapsed_ms_and_legacy_elapsed_ms_fallback(self) -> None:
        from stats import aggregate_track_a_records

        base_grade = {
            "passed": True,
            "anchor_hit": True,
            "pull_hit": True,
            "deny_leak": 0,
            "deny_direct_count": 0,
            "deny_whitebear_count": 0,
            "deny_ecosystem_count": 0,
            "repetition_collapsed": False,
        }
        records = [
            # Legacy record without total_elapsed_ms or host_device_mem_* (falls back to elapsed_ms)
            {
                "error": None,
                "grade": base_grade,
                "telemetry": {
                    "elapsed_ms": 120,
                    "ttft_ms": 20,
                    "host_vram_used_mib": 4000,
                },
            },
            # New record with aborted rewind + transient 429/503 retry cost aggregated into total_elapsed_ms
            {
                "error": None,
                "grade": base_grade,
                "telemetry": {
                    "elapsed_ms": 100,
                    "aborted_elapsed_ms": 80,
                    "transient_retry_count": 1,
                    "transient_retry_elapsed_ms": 35,
                    "total_elapsed_ms": 215,
                    "rewinds_performed": 1,
                    "ttft_ms": 25,
                    "host_device_mem_used_mib": 4000,
                },
            },
        ]
        agg = aggregate_track_a_records(records)
        self.assertEqual(agg["elapsed_ms"]["min"], 120.0)
        self.assertEqual(agg["elapsed_ms"]["max"], 215.0)
        self.assertEqual(agg["aborted_elapsed_ms"]["count"], 1)
        self.assertEqual(agg["aborted_elapsed_ms"]["median"], 80.0)
        self.assertEqual(agg["transient_retry_turn_count"], 1)
        self.assertEqual(agg["transient_retry_elapsed_ms"]["count"], 1)
        self.assertEqual(agg["transient_retry_elapsed_ms"]["median"], 35.0)
        self.assertEqual(agg["rewind_turn_count"], 1)

    def test_run_bench_cross_os_default_exe_paths(self) -> None:
        from run_bench import default_exe_paths, parse_args

        win_srv, win_drv = default_exe_paths("win32")
        self.assertTrue(win_srv.endswith("llama-server.exe"))
        self.assertTrue(win_drv.endswith("shadow_llama_bench.exe"))

        for unix_plat in ("linux", "darwin"):
            u_srv, u_drv = default_exe_paths(unix_plat)
            self.assertTrue(u_srv.endswith("llama-server"))
            self.assertTrue(u_drv.endswith("shadow_llama_bench"))
            self.assertFalse(u_srv.endswith(".exe"))
            self.assertFalse(u_drv.endswith(".exe"))

        parsed = parse_args([])
        exp_srv, exp_drv = default_exe_paths()
        self.assertEqual(parsed.server_exe, exp_srv)
        self.assertEqual(parsed.driver_exe, exp_drv)


if __name__ == "__main__":
    unittest.main()
