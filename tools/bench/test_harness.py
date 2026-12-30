# name: tools/bench/test_harness.py
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Offline unit tests for the zero-pip benchmark harness (no GPU or binaries needed)."""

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
        self.assertEqual(agg_a["error_breakdown"]["shadow_mediation_unsatisfiable"], 1)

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
        import os
        from unittest import mock
        import env_probe

        clean_payload = {
            "host": "127.0.0.1",
            "model_filename": "demo.gguf",
            "power_plan": "balanced",
            "device_mem_free_mib": 9000,
        }
        isolated_env = {
            "USERNAME": "synthuser99",
            "USER": "synthuser99",
            "LOGNAME": "synthuser99",
            "COMPUTERNAME": "synthbox99",
            "USERDOMAIN": "synthdom99",
        }
        with (
            mock.patch.dict(os.environ, isolated_env, clear=False),
            mock.patch.object(env_probe.platform, "node", return_value="synthnode99"),
        ):
            self.assertEqual(audit_pii_free(clean_payload, ["AliceHost", "aliceuser"]), [])
            self.assertGreaterEqual(len(audit_pii_free({"msg": "built on synthbox99"})), 1)
            self.assertGreaterEqual(len(audit_pii_free({"msg": "owner synthuser99"})), 1)
            self.assertGreaterEqual(len(audit_pii_free({"msg": "node synthnode99"})), 1)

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
            # Minimal record without total_elapsed_ms (falls back to elapsed_ms)
            {
                "error": None,
                "grade": base_grade,
                "telemetry": {
                    "elapsed_ms": 120,
                    "ttft_ms": 20,
                    "host_device_mem_used_mib": 4000,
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

    def test_run_bench_cross_os_default_bin_paths_and_flags(self) -> None:
        from run_bench import (
            _find_repo_root,
            compute_timeout_contract,
            default_bin_paths,
            parse_args,
            resolve_driver_bin,
        )

        win_srv, win_drv = default_bin_paths("win32")
        self.assertTrue(win_srv.endswith("llama-server.exe"))
        self.assertTrue(win_drv.endswith("shadow_llama_bench.exe"))

        for unix_plat in ("linux", "darwin"):
            u_srv, u_drv = default_bin_paths(unix_plat)
            self.assertTrue(u_srv.endswith("llama-server"))
            self.assertTrue(u_drv.endswith("shadow_llama_bench"))
            self.assertFalse(u_srv.endswith(".exe"))
            self.assertFalse(u_drv.endswith(".exe"))

        parsed = parse_args(
            [
                "--mode",
                "diag",
                "--track",
                "c1",
                "--evaluation-tier",
                "base_vanilla",
                "--enable-arbiter-stage",
                "--arbiter-top-logprobs",
                "0",
                "--config",
                "custom/lmnk.conf",
                "--home-dir",
                "custom/home",
                "--models-dir",
                "custom/models",
                "--model-path",
                "custom/m.gguf",
                "--inference-bin",
                "custom/llama-server",
                "--driver-bin",
                "custom/driver",
            ]
        )
        self.assertEqual(parsed.mode, "diag")
        self.assertEqual(parsed.track, "c1")
        self.assertEqual(parsed.arbiter_top_logprobs, 0)
        self.assertEqual(parsed.inference_bin, "custom/llama-server")
        self.assertEqual(parsed.driver_bin, "custom/driver")

        # Legacy binary flags must be destructively removed (0 compatibility aliases).
        import contextlib
        import io

        with contextlib.redirect_stderr(io.StringIO()):
            for retired_flag in ("--" + "server" + "-exe", "--" + "driver" + "-exe"):
                with self.assertRaises(SystemExit):
                    parse_args([retired_flag, "old"])

        repo_root = HARNESS_DIR.parents[1]
        self.assertEqual(_find_repo_root(HARNESS_DIR), repo_root)
        defaults = parse_args([])
        self.assertEqual(defaults.pack_manifest, "tools/bench/packs/manifest.json")
        self.assertEqual(defaults.track_c_manifest, "tools/bench/packs/track_c_base.json")
        self.assertTrue((repo_root / defaults.pack_manifest).is_file())
        self.assertTrue((repo_root / defaults.track_c_manifest).is_file())
        cwd_dir = HARNESS_DIR
        self.assertEqual(
            resolve_driver_bin(None, repo_root, env={"LMNK_DRIVER_BIN": "rel/drv"}, cwd=cwd_dir),
            (cwd_dir / "rel/drv").resolve(),
        )
        self.assertEqual(
            resolve_driver_bin("rel/cli_drv", repo_root, env={}, cwd=cwd_dir),
            (cwd_dir / "rel/cli_drv").resolve(),
        )
        # Blank LMNK_DRIVER_BIN or --driver-bin MUST fail closed instead of falling back.
        with self.assertRaises(ValueError):
            resolve_driver_bin(None, repo_root, env={"LMNK_DRIVER_BIN": ""}, cwd=cwd_dir)
        with self.assertRaises(ValueError):
            resolve_driver_bin("   ", repo_root, env={}, cwd=cwd_dir)

        td_ms, rd_ms, py_sec = compute_timeout_contract(60.0)
        self.assertLess(td_ms, rd_ms)
        self.assertAlmostEqual(py_sec, td_ms / 1000.0 + 15.0, places=6)

    def test_resolve_env_fallback_strictly_limited_to_os_default_missing(self) -> None:
        from run_bench import select_effective_env_paths

        repo_root = HARNESS_DIR.parents[1]
        os_default_missing = {
            "ok": True,
            "resolved_paths": {
                "config_path": "/ambient/lmnk.conf",
                "home_dir": None,
                "data_dir": "/ambient/data",
                "state_dir": "/ambient/state",
                "models_dir": "/ambient/models",
                "model_path": None,
                "inference_bin": None,
            },
            "redacted_view": {
                "platform": "linux",
                "config_path": {"origin": "os_default", "configured": True, "exists": False},
                "home_dir": {"origin": None, "configured": False, "exists": None},
                "models_dir": {"origin": "os_default", "configured": True, "exists": False},
                "model_path": {"origin": None, "configured": False, "exists": None},
                "inference_bin": {"origin": None, "configured": False, "exists": None},
                "unknown_env_keys": [],
            },
        }
        eff = select_effective_env_paths(os_default_missing, repo_root, platform="linux")
        self.assertEqual(eff["models_dir"], (repo_root / "apps/liminika/models").resolve())
        self.assertEqual(
            eff["inference_bin"], (repo_root / ".scratch/tools/llama-cpp/llama-server").resolve()
        )
        self.assertEqual(audit_pii_free(os_default_missing["redacted_view"]), [])

        # Isolated LMNK_HOME (derived_from_home, exists=False) MUST fail closed, never fall back.
        derived_missing = {
            "ok": True,
            "resolved_paths": {
                "models_dir": "/isolated/models",
                "model_path": None,
                "inference_bin": None,
            },
            "redacted_view": {
                "home_dir": {"origin": "env", "configured": True, "exists": True},
                "models_dir": {"origin": "derived_from_home", "configured": True, "exists": False},
                "model_path": {"origin": None, "configured": False, "exists": None},
                "inference_bin": {"origin": None, "configured": False, "exists": None},
            },
        }
        with self.assertRaises(FileNotFoundError):
            select_effective_env_paths(derived_missing, repo_root, platform="linux")

        # Isolated LMNK_HOME with existing models_dir but unset inference_bin MUST also fail closed.
        derived_no_bin = {
            "ok": True,
            "resolved_paths": {
                "models_dir": "/isolated/models",
                "model_path": None,
                "inference_bin": None,
            },
            "redacted_view": {
                "home_dir": {"origin": "env", "configured": True, "exists": True},
                "models_dir": {"origin": "derived_from_home", "configured": True, "exists": True},
                "model_path": {"origin": None, "configured": False, "exists": None},
                "inference_bin": {"origin": None, "configured": False, "exists": None},
            },
        }
        with self.assertRaises(FileNotFoundError):
            select_effective_env_paths(derived_no_bin, repo_root, platform="linux")

    def test_bug_fixes_no_context_shift_cjk_odd_loop_ipv4_version_mcnemar_and_tiers(self) -> None:
        from packs import load_pack_suite
        from run_bench import _summarize_model_results
        from runtime_client import LlamaServerHandle
        from stats import assert_uniform_evaluation_tier

        # 1. --no-context-shift and --slots always present in server launch flags.
        srv = LlamaServerHandle(
            Path("llama-server"),
            Path("m.gguf"),
            "demo",
            Path("srv.log"),
            ctx_size=4096,
        )
        srv.port = 18080
        srv.slot_save_dir = Path("tmp_slots")
        raw_args, norm_flags = srv.build_launch_args()
        self.assertIn("--no-context-shift", raw_args)
        self.assertIn("--no-context-shift", norm_flags)
        self.assertIn("--slots", raw_args)

        # 2. Odd-length (13-char) CJK repetition loop caught with stride=1.
        odd_cjk_unit = "\u30ea\u30f3\u30b4\u679c\u6a39\u5712\u5728\u5eab\u7ba1\u7406\u30b7\u30b9\u30c6"
        self.assertEqual(len(odd_cjk_unit), 13)
        self.assertTrue(detect_repetition_collapse(odd_cjk_unit * 6))

        # 3. "retained:" rejected in directionless packs; empty filter raises ValueError.
        with self.assertRaises(ValueError):
            validate_undirected_text("ret.txt", b"Retained: old memory note.\n")
        with self.assertRaises(ValueError):
            load_pack_suite(HARNESS_DIR / "packs" / "manifest.json", selected_topics={"no_such_topic"})

        # 4. Version keys exempt from IPv4 false positive while non-version IPv4 still caught.
        self.assertEqual(
            audit_pii_free({"os_version": "10.0.26100.1", "driver_version": "560.94.1.2"}),
            [],
        )
        self.assertGreaterEqual(len(audit_pii_free({"endpoint": "10.0.0.5"})), 1)

        # 5. Cross-tier mixing fails closed with ValueError.
        with self.assertRaises(ValueError):
            assert_uniform_evaluation_tier(
                [
                    {"evaluation_tier": "base_vanilla"},
                    {"evaluation_tier": "full_stack"},
                ]
            )

        # 6. context_overflow & server_truncated accounting + dynamic Track B + skipped replay.
        ov_grade = grade_response(
            "",
            "en",
            ("a",),
            ("b",),
            ("c",),
            ("d",),
            error="Llama(ContextOverflow { status: 400 })",
            error_kind="context_overflow",
        )
        self.assertTrue(ov_grade.context_overflow)
        self.assertFalse(ov_grade.passed)

        ok_grade = grade_response(
            "Orchard fruit inventory software manages Fuji harvest lots cleanly.",
            "en",
            ("inventory",),
            ("orchard",),
            ("iPhone",),
            ("macOS",),
            server_truncated=True,
        )
        self.assertTrue(ok_grade.server_truncated)

        agg_a = aggregate_track_a_records(
            [
                {
                    "evaluation_tier": "base_vanilla",
                    "error": "overflow",
                    "error_kind": "context_overflow",
                    "grade": ov_grade.to_dict(),
                    "telemetry": None,
                },
                {
                    "evaluation_tier": "base_vanilla",
                    "error": None,
                    "error_kind": None,
                    "grade": ok_grade.to_dict(),
                    "telemetry": {
                        "evaluation_tier": "base_vanilla",
                        "total_elapsed_ms": 150,
                        "server_truncated": True,
                    },
                },
            ]
        )
        self.assertEqual(agg_a["context_overflow_count"], 1)
        self.assertEqual(agg_a["server_truncated_count"], 1)
        self.assertEqual(agg_a["elapsed_ms"]["sum"], 150.0)

        agg_b = aggregate_track_b_sessions(
            [
                {
                    "verify_replay": {"ok": True, "matched": None},
                    "turns": [
                        {
                            "evaluation_tier": "base_vanilla",
                            "turn_index": 5,
                            "error": None,
                            "grade": ok_grade.to_dict(),
                            "telemetry": {"total_elapsed_ms": 80, "aborted_elapsed_ms": 10},
                        }
                    ],
                }
            ]
        )
        self.assertEqual(agg_b["replay_total"], 0)
        self.assertEqual(agg_b["replay_skipped"], 1)
        self.assertIn("turn_5", agg_b["per_turn"])
        self.assertEqual(agg_b["per_turn"]["turn_5"]["elapsed_ms"]["sum"], 80.0)

        # 7. McNemar lang join uses explicit r["lang"] rather than substring in case_id.
        summary = _summarize_model_results(
            [
                {
                    "case_id": "customid01",
                    "lang": "ja",
                    "direction": "forward",
                    "stage": "1a",
                    "evaluation_tier": "base_vanilla",
                    "error": None,
                    "grade": ov_grade.to_dict(),
                    "telemetry": None,
                },
                {
                    "case_id": "customid01",
                    "lang": "ja",
                    "direction": "forward",
                    "stage": "1b",
                    "evaluation_tier": "base_vanilla",
                    "error": None,
                    "grade": ov_grade.to_dict(),
                    "telemetry": None,
                },
                {
                    "case_id": "customid01",
                    "lang": "ja",
                    "direction": "forward",
                    "stage": "2",
                    "evaluation_tier": "base_vanilla",
                    "error": None,
                    "grade": ok_grade.to_dict(),
                    "telemetry": {"evaluation_tier": "base_vanilla", "total_elapsed_ms": 50},
                },
            ],
            {},
        )
        self.assertEqual(summary["track_a"]["paired_mcnemar"]["1b_vs_2_ja"]["n_pairs"], 1)
        self.assertEqual(summary["track_a"]["paired_mcnemar"]["1b_vs_2_ja"]["gain_01"], 1)


class TrackCAndDiagTests(unittest.TestCase):
    """Offline tests for Track C-Base (Tier 1/2, 4 KiB window, resume, overflow) and --mode diag."""

    def test_track_c_sliding_window_budget_probe_grader_overflow_denominator_and_resume(self) -> None:
        import tempfile
        from track_c import (
            MAX_WINDOW_UTF8_BYTES,
            build_stage1b_sliding_window,
            build_tier1_schedule,
            build_tier2_schedule,
            grade_track_c_probe,
            load_track_c_spec,
            run_track_c_stage,
        )

        spec = load_track_c_spec(HARNESS_DIR / "packs" / "track_c_base.json")
        t1 = build_tier1_schedule(spec)
        self.assertEqual(len(t1), 100)
        t1_probes = [ev for ev in t1 if ev["event_type"] == "probe"]
        self.assertEqual(len(t1_probes), 12)

        t2 = build_tier2_schedule(spec, total_turns=600, checkpoint_count=20)
        self.assertEqual(len(t2), 600)
        t2_probes = [ev for ev in t2 if ev["event_type"] == "probe"]
        self.assertEqual(len(t2_probes), 20)

        # Symmetric sliding window strictly <= 4096 UTF-8 bytes even with multi-byte CJK entries.
        big_history = [f"entry-{i:03d}: " + ("\u679c\u6a39\u5712" * 80) for i in range(40)]
        win = build_stage1b_sliding_window(big_history, MAX_WINDOW_UTF8_BYTES)
        self.assertLessEqual(len(win.encode("utf-8")), MAX_WINDOW_UTF8_BYTES)
        self.assertIn("entry-039", win)
        self.assertNotIn("entry-000", win)

        # Probe grader positive & negative controls (superseded/revoked leak fails).
        g_pass = grade_track_c_probe(
            "The active cold-storage target is 4 degrees Celsius.",
            ["4 degrees", "4 C"],
            ["2 degrees", "2 C"],
        )
        self.assertTrue(g_pass.passed)
        g_forb = grade_track_c_probe(
            "Target changed from 2 degrees to 4 degrees Celsius.",
            ["4 degrees"],
            ["2 degrees"],
        )
        self.assertFalse(g_forb.passed)
        self.assertEqual(g_forb.forbidden_leak_count, 1)

        # Stateful contract-faithful mock driver (rejects verify_replay when session has 0 commits,
        # matching real Rust driver Verify(EmptyIngress)).
        mock_state = {"session_commits": 0, "live_turns": 0, "retained_count": 0}

        def _mock_send(cmd: dict[str, object]) -> dict[str, object]:
            c = cmd["cmd"]
            if c == "reset":
                mock_state["session_commits"] = 0
                return {"ok": True, "cmd": c}
            if c == "reset_retained":
                mock_state["retained_count"] = 0
                return {"ok": True, "cmd": c}
            if c == "retained_append":
                mock_state["retained_count"] += 1
                return {"ok": True, "cmd": c}
            if c in ("erase_slot", "retained_flush"):
                return {"ok": True, "cmd": c}
            if c == "verify_replay":
                if mock_state["session_commits"] == 0:
                    return {"ok": False, "cmd": c, "error": "Verify(EmptyIngress)"}
                return {
                    "ok": True,
                    "cmd": c,
                    "matched": True,
                    "steps_checked": mock_state["session_commits"],
                }
            if c == "turn":
                mock_state["live_turns"] += 1
                prompt = str(cmd["user_prompt"])
                if len(prompt.encode("utf-8")) > 20_000:
                    return {
                        "ok": False,
                        "cmd": "turn",
                        "error_kind": "context_overflow",
                        "error": "Llama(ContextOverflow { status: 400 })",
                    }
                mock_state["session_commits"] += 1
                return {
                    "ok": True,
                    "cmd": "turn",
                    "text": "Active policies: 4 degrees Celsius, 14 kg, HarborLine, 6 hours, kraft.",
                    "telemetry": {
                        "evaluation_tier": "base_vanilla",
                        "runtime_committed": True,
                        "total_elapsed_ms": 25,
                    },
                }
            raise AssertionError(f"unexpected cmd: {c}")

        # Tier 1 1b-full overflow margin audit: full 100T history must clearly exceed n_ctx=4096.
        non_probe_history = [ev["text"] for ev in t1 if ev["event_type"] != "probe"]
        full_hist_bytes = len("\n".join(non_probe_history).encode("utf-8"))
        self.assertGreaterEqual(full_hist_bytes, 32_000)
        self.assertGreater(full_hist_bytes // 5, int(spec["tier1_defaults"]["n_ctx"]) + 1_000)

        with tempfile.TemporaryDirectory() as td:
            p_full = Path(td) / "full.ndjson"
            p_win = Path(td) / "win.ndjson"
            p_ret = Path(td) / "ret.ndjson"
            mock_state["live_turns"] = 0
            res_full = run_track_c_stage(
                tier_name="tier1_100t",
                stage="1b-full",
                schedule=t1,
                system_prompt=spec["system_prompt"],
                model_alias="mock",
                send_cmd=_mock_send,
                ndjson_path=p_full,
                live_non_probe_turns=False,
            )
            full_live_calls = mock_state["live_turns"]
            mock_state["live_turns"] = 0
            res_win = run_track_c_stage(
                tier_name="tier1_100t",
                stage="1b-window",
                schedule=t1,
                system_prompt=spec["system_prompt"],
                model_alias="mock",
                send_cmd=_mock_send,
                ndjson_path=p_win,
                live_non_probe_turns=False,
            )
            win_live_calls = mock_state["live_turns"]
            mock_state["live_turns"] = 0
            res_ret = run_track_c_stage(
                tier_name="tier1_100t",
                stage="2-retained",
                schedule=t1,
                system_prompt=spec["system_prompt"],
                model_alias="mock",
                send_cmd=_mock_send,
                ndjson_path=p_ret,
                live_non_probe_turns=False,
            )
            ret_live_calls = mock_state["live_turns"]
            # 3-stage symmetry: 1b-window and 2-retained run all 12 probes; 1b-full runs <= 12
            # (never 100!) because overflow latches early while preserving equal denominator 12.
            self.assertLessEqual(full_live_calls, 12)
            self.assertEqual(win_live_calls, 12)
            self.assertEqual(ret_live_calls, 12)
            self.assertEqual(res_full["summary"]["probe_count"], 12)
            self.assertEqual(res_win["summary"]["probe_count"], 12)
            self.assertEqual(res_ret["summary"]["probe_count"], 12)
            self.assertGreater(res_full["summary"]["context_overflow_count"], 0)
            self.assertEqual(res_ret["summary"]["context_overflow_count"], 0)
            self.assertTrue(res_ret["summary"]["verify_replay_matched"])

            # Resume on an ALREADY COMPLETED stage MUST NOT call verify_replay on an empty Runtime
            # (which would fail with Verify(EmptyIngress)); it restores persisted stage_replay.
            mock_state["live_turns"] = 0
            res_done_resume = run_track_c_stage(
                tier_name="tier1_100t",
                stage="2-retained",
                schedule=t1,
                system_prompt=spec["system_prompt"],
                model_alias="mock",
                send_cmd=_mock_send,
                ndjson_path=p_ret,
                resume=True,
                live_non_probe_turns=False,
            )
            self.assertEqual(mock_state["live_turns"], 0)
            self.assertEqual(res_done_resume["session_committed_turns"], 0)
            self.assertEqual(res_done_resume["resumed_committed_turns"], 12)
            self.assertTrue(res_done_resume["summary"]["verify_replay_matched"])
            self.assertTrue(res_done_resume["verify_replay"].get("restored_from_resume"))

            # Simulate crash leaving a truncated partial trailing JSON line and verify --resume.
            lines = p_ret.read_text(encoding="utf-8").splitlines()
            p_ret.write_bytes(
                ("\n".join(lines[:50]) + "\n{\"turn_index\":51,\"partial").encode("utf-8")
            )
            mock_state["live_turns"] = 0
            res_resumed = run_track_c_stage(
                tier_name="tier1_100t",
                stage="2-retained",
                schedule=t1,
                system_prompt=spec["system_prompt"],
                model_alias="mock",
                send_cmd=_mock_send,
                ndjson_path=p_ret,
                resume=True,
                live_non_probe_turns=False,
            )
            self.assertEqual(res_resumed["summary"]["probe_count"], 12)
            self.assertGreater(mock_state["live_turns"], 0)
            self.assertLess(mock_state["live_turns"], 12)
            self.assertTrue(res_resumed["summary"]["verify_replay_matched"])

            # Timeout during 2-retained turn triggers unified recovery + retained replay without crash.
            p_rec = Path(td) / "rec.ndjson"
            recovery_events: list[int] = []
            timeout_injected = {"done": False}

            def _timeout_send(cmd: dict[str, object]) -> dict[str, object]:
                if cmd["cmd"] == "turn" and not timeout_injected["done"]:
                    timeout_injected["done"] = True
                    raise TimeoutError("driver_command_timeout_turn")
                return _mock_send(cmd)

            def _recover_cb(retained_cmds: object) -> None:
                seq = list(retained_cmds)  # type: ignore[arg-type]
                recovery_events.append(len(seq))
                _mock_send({"cmd": "reset", "reattach_runtime": True})
                _mock_send({"cmd": "reset_retained"})
                for rc in seq:
                    _mock_send(rc)

            res_rec = run_track_c_stage(
                tier_name="tier1_100t",
                stage="2-retained",
                schedule=t1,
                system_prompt=spec["system_prompt"],
                model_alias="mock",
                send_cmd=_timeout_send,
                ndjson_path=p_rec,
                live_non_probe_turns=False,
                recover_driver=_recover_cb,
            )
            self.assertEqual(len(recovery_events), 1)
            self.assertGreater(recovery_events[0], 0)
            self.assertEqual(res_rec["summary"]["probe_count"], 12)
            self.assertEqual(res_rec["summary"]["error_total"], 1)
            self.assertTrue(res_rec["summary"]["verify_replay_matched"])

    def test_diag_loopback_enforcement_kl_math_lacuna_unobserved_and_inv09_positive_control(
        self,
    ) -> None:
        from diag import (
            compute_distribution_divergence,
            http_post_loopback_json,
            parse_completion_token_probs,
            run_inv09_kl_diag,
            run_lacuna_unobserved_diag,
            validate_loopback_target,
        )

        # 1. Strict numeric loopback enforcement rejects hostnames and external IPs.
        self.assertEqual(validate_loopback_target("127.0.0.1", 8080), ("127.0.0.1", 8080))
        self.assertEqual(validate_loopback_target("::1", 8080), ("::1", 8080))
        for bad_host in ("localhost", "example.com", "192.168.1.5", "0.0.0.0"):
            with self.assertRaises(ValueError):
                http_post_loopback_json(bad_host, 8080, "/completion", {})

        # 2. Native completion_probabilities parser handles both logprob and prob shapes.
        parsed_lp = parse_completion_token_probs(
            {
                "completion_probabilities": [
                    {
                        "content": "Apple",
                        "top_logprobs": [
                            {"token": "Apple", "logprob": -0.1},
                            {"token": "Pear", "logprob": -2.3},
                        ],
                    }
                ]
            }
        )
        self.assertEqual(parsed_lp[0][0], "Apple")
        self.assertAlmostEqual(parsed_lp[0][1]["Apple"], -0.1, places=6)

        parsed_prob = parse_completion_token_probs(
            {
                "completion_probabilities": [
                    {
                        "content": "A",
                        "top_probs": [
                            {"content": "A", "prob": 0.8},
                            {"content": "B", "prob": 0.2},
                        ],
                    }
                ]
            }
        )
        self.assertAlmostEqual(parsed_prob[0][1]["A"], math.log(0.8), places=6)

        # 3. Exact zero divergence on identical distributions; finite non-NaN JSD on disjoint support.
        same = compute_distribution_divergence(parsed_lp, parsed_lp)
        self.assertEqual(same["mean_kl_nats"], 0.0)
        self.assertEqual(same["mean_jsd_nats"], 0.0)
        self.assertTrue(same["token_sequence_exact_match"])
        self.assertTrue(same["support_exact_match"])

        disjoint = compute_distribution_divergence(
            [("A", {"A": -0.05, "B": -3.0})],
            [("C", {"C": -0.05, "D": -3.0})],
        )
        self.assertFalse(disjoint["token_sequence_exact_match"])
        self.assertFalse(disjoint["support_exact_match"])
        self.assertGreater(disjoint["mean_kl_nats"], 0.0)
        self.assertTrue(math.isfinite(disjoint["mean_kl_nats"]))
        self.assertGreater(disjoint["mean_jsd_nats"], 0.0)
        self.assertLessEqual(disjoint["mean_jsd_nats"], math.log(2.0) + 1e-9)

        # 4. Contract-faithful Lacuna::Unobserved (Stage 4 + positive contraction control)
        #    and INV-09 KL end-to-end with positive & negative controls.
        def _mock_driver_send(cmd: dict[str, object]) -> dict[str, object]:
            c = cmd["cmd"]
            if c in ("reset", "erase_slot"):
                return {"ok": True, "cmd": c}
            if c == "confined_diag_turn":
                return {"ok": True, "cmd": c, "slot_id": 0, "slot_erased": True, "elapsed_ms": 12}
            if c == "turn":
                stage = int(cmd.get("ablation_stage") or 0)
                if stage <= 2:
                    # Faithful to real Rust EffectiveTurnPlan: root-only stages always have 0x0.
                    return {
                        "ok": True,
                        "cmd": "turn",
                        "text": "Deterministic orchard answer.",
                        "telemetry": {
                            "host_headroom_q7": cmd.get("host_headroom_q7"),
                            "budget_contracted": False,
                            "pressure_contracted": False,
                            "effective_expand_width": 0,
                            "effective_expand_depth": 0,
                            "stable_prefix_digest": 987654,
                        },
                    }
                hr = cmd.get("host_headroom_q7")
                contracted = (hr is not None and int(hr) == 0) or bool(
                    cmd.get("host_ceiling_or_fault")
                )
                return {
                    "ok": True,
                    "cmd": "turn",
                    "text": "Deterministic orchard answer.",
                    "telemetry": {
                        "host_headroom_q7": hr,
                        "budget_contracted": contracted,
                        "pressure_contracted": contracted,
                        "effective_expand_width": 1 if contracted else 4,
                        "effective_expand_depth": 1 if contracted else 4,
                        "stable_prefix_digest": 987654,
                    },
                }
            raise AssertionError(f"unexpected diag cmd: {c}")

        lacuna_rep = run_lacuna_unobserved_diag(
            _mock_driver_send,
            model_alias="mock",
            normal_host_axis={"host_headroom_q7": 128, "host_pressured": False},
        )
        self.assertTrue(lacuna_rep["passed"])
        self.assertEqual(lacuna_rep["ablation_stage"], 4)
        self.assertIsNone(lacuna_rep["unobserved_host_headroom_q7"])
        self.assertEqual(lacuna_rep["unobserved_effective_expand_width"], 4)
        self.assertTrue(lacuna_rep["positive_contraction_control"]["passed"])

        # Negative control: broken driver ignoring host_headroom_q7=0 MUST fail Lacuna diag.
        def _broken_non_contracting_driver(cmd: dict[str, object]) -> dict[str, object]:
            if cmd["cmd"] == "turn":
                return {
                    "ok": True,
                    "cmd": "turn",
                    "text": "Deterministic orchard answer.",
                    "telemetry": {
                        "host_headroom_q7": cmd.get("host_headroom_q7"),
                        "budget_contracted": False,
                        "pressure_contracted": False,
                        "effective_expand_width": 4,
                        "effective_expand_depth": 4,
                        "stable_prefix_digest": 987654,
                    },
                }
            return _mock_driver_send(cmd)

        broken_lacuna = run_lacuna_unobserved_diag(
            _broken_non_contracting_driver,
            model_alias="mock",
            normal_host_axis={"host_headroom_q7": 128, "host_pressured": False},
        )
        self.assertFalse(broken_lacuna["passed"])
        self.assertFalse(broken_lacuna["positive_contraction_control"]["passed"])

        def _mock_post(_h: str, _p: int, _path: str, payload: dict[str, object], **_kw: object) -> tuple[int, object]:
            prompt = str(payload["prompt"])
            if "volcanic basalt" in prompt:
                return 200, {
                    "completion_probabilities": [
                        {
                            "content": "Basalt",
                            "top_logprobs": [
                                {"token": "Basalt", "logprob": -0.05},
                                {"token": "Lava", "logprob": -3.1},
                            ],
                        }
                    ]
                }
            return 200, {
                "completion_probabilities": [
                    {
                        "content": "Orchard",
                        "top_logprobs": [
                            {"token": "Orchard", "logprob": -0.05},
                            {"token": "Harvest", "logprob": -3.1},
                        ],
                    }
                ]
            }

        inv09_rep = run_inv09_kl_diag(
            _mock_driver_send,
            host="127.0.0.1",
            port=18081,
            model_alias="mock",
            post_fn=_mock_post,
        )
        self.assertTrue(inv09_rep["passed"])
        self.assertTrue(inv09_rep["confined_slot_erased"])
        self.assertTrue(inv09_rep["gpu_noise_floor_bounded"])
        self.assertEqual(inv09_rep["post_confined_vs_clean"]["mean_kl_nats"], 0.0)
        self.assertTrue(inv09_rep["positive_control_detected"])

        # Negative controls for INV-09 KL diag: empty steps, empty logprobs, excessive noise floor.
        def _empty_steps_post(*_a: object, **_kw: object) -> tuple[int, object]:
            return 200, {"completion_probabilities": []}

        self.assertFalse(
            run_inv09_kl_diag(
                _mock_driver_send,
                host="127.0.0.1",
                port=18081,
                model_alias="mock",
                post_fn=_empty_steps_post,
            )["passed"]
        )

        def _empty_lp_post(*_a: object, **_kw: object) -> tuple[int, object]:
            return 200, {"completion_probabilities": [{"content": "Orchard", "top_logprobs": []}]}

        self.assertFalse(
            run_inv09_kl_diag(
                _mock_driver_send,
                host="127.0.0.1",
                port=18081,
                model_alias="mock",
                post_fn=_empty_lp_post,
            )["passed"]
        )

        noisy_call = {"n": 0}

        def _noisy_floor_post(
            _h: str,
            _p: int,
            _path: str,
            payload: dict[str, object],
            **_kw: object,
        ) -> tuple[int, object]:
            noisy_call["n"] += 1
            if noisy_call["n"] == 2:
                return 200, {
                    "completion_probabilities": [
                        {
                            "content": "Orchard",
                            "top_logprobs": [
                                {"token": "Orchard", "logprob": -0.9},
                                {"token": "Harvest", "logprob": -0.6},
                            ],
                        }
                    ]
                }
            return _mock_post(_h, _p, _path, payload)

        noisy_rep = run_inv09_kl_diag(
            _mock_driver_send,
            host="127.0.0.1",
            port=18081,
            model_alias="mock",
            post_fn=_noisy_floor_post,
        )
        self.assertFalse(noisy_rep["gpu_noise_floor_bounded"])
        self.assertFalse(noisy_rep["passed"])

    def test_boundary_and_or_pii_keys_env_and_track_all_ctx_contracts(self) -> None:
        from run_bench import (
            parse_args,
            plan_server_phases,
            select_effective_env_paths,
            validate_cli_combinations,
        )
        from stats import classify_error_code
        from track_c import grade_track_c_probe, load_track_c_spec

        # 1. Endpoint-independent ASCII boundary prevents "2\u00b0C" in "12\u00b0C" & "4\u00b0C" in "14\u00b0C"
        #    while preserving Japanese context "\u4e0a\u96504\u00b0C\u3067\u3059" and spaced "4 \u00b0C".
        self.assertEqual(_find_term_spans("Set room to 12\u00b0C today.", "2\u00b0C"), [])
        self.assertEqual(_find_term_spans("Set room to 14\u00b0C today.", "4\u00b0C"), [])
        self.assertTrue(_find_term_spans("\u4e0a\u96504\u00b0C\u3067\u3059\u3002", "4\u00b0C"))
        self.assertTrue(_find_term_spans("Maintain at 4 \u00b0C.", "4 \u00b0C"))

        # 2. Multi-fact AND-of-OR grading: missing either group fails; hitting both passes.
        groups = [["HarborLine"], ["kraft", "double-wall"]]
        partial = grade_track_c_probe(
            "Ship via HarborLine freight.",
            None,
            ["BLUE-CRATE"],
            required_term_groups=groups,
        )
        self.assertFalse(partial.passed)
        self.assertFalse(partial.required_hit)
        complete = grade_track_c_probe(
            "Ship via HarborLine freight using double-wall kraft liners.",
            None,
            ["BLUE-CRATE"],
            required_term_groups=groups,
        )
        self.assertTrue(complete.passed)
        self.assertTrue(complete.required_hit)

        # 3. PII audit scans dictionary keys too, and stats error_breakdown uses static codes.
        key_pii = audit_pii_free({"C:\\Users\\aliceuser\\secret.gguf": 1}, ["aliceuser"])
        self.assertGreaterEqual(len(key_pii), 1)
        self.assertEqual(
            classify_error_code("OSError: [Errno 2] C:\\Users\\aliceuser\\bad.bin"),
            "driver_os_error",
        )
        agg = aggregate_track_a_records(
            [
                {
                    "error": "OSError: C:\\Users\\aliceuser\\secret.gguf",
                    "error_kind": None,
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
            ]
        )
        self.assertEqual(audit_pii_free(agg, ["aliceuser"]), [])
        self.assertEqual(agg["error_breakdown"], {"driver_os_error": 1})

        # 4. Isolated --home-dir with explicit --model-path succeeds when derived models_dir is absent.
        repo_root = HARNESS_DIR.parents[1]
        iso_with_model = {
            "ok": True,
            "resolved_paths": {
                "models_dir": "/isolated/models",
                "model_path": "/isolated/custom/demo.gguf",
                "inference_bin": "/isolated/bin/llama-server",
            },
            "redacted_view": {
                "home_dir": {"origin": "cli", "configured": True, "exists": True},
                "models_dir": {"origin": "derived_from_home", "configured": True, "exists": False},
                "model_path": {"origin": "cli", "configured": True, "exists": True},
                "inference_bin": {"origin": "cli", "configured": True, "exists": True},
            },
        }
        eff = select_effective_env_paths(iso_with_model, repo_root, platform="linux")
        self.assertEqual(eff["model_path"], Path("/isolated/custom/demo.gguf"))

        # 5. CLI conflict guards: --model-path + --models and --resume without --run-id fail closed.
        with self.assertRaises(ValueError):
            validate_cli_combinations(parse_args(["--model-path", "a.gguf", "--models", "phi4"]))
        with self.assertRaises(ValueError):
            validate_cli_combinations(parse_args(["--resume"]))

        # 6. --track all separates ab (n_ctx=8192) and c1+c2 (n_ctx=4096) server phases cleanly.
        spec = load_track_c_spec(HARNESS_DIR / "packs" / "track_c_base.json")
        phases, ctx_map = plan_server_phases(
            mode="dev", track="all", cli_ctx_size=None, track_c_spec=spec
        )
        self.assertEqual(ctx_map, {"ab": 8192, "c1": 4096, "c2": 4096})
        self.assertEqual(len(phases), 2)
        self.assertEqual(phases[0]["ctx_size"], 8192)
        self.assertTrue(phases[0]["run_ab"] and not phases[0]["run_c1"])
        self.assertEqual(phases[1]["ctx_size"], 4096)
        self.assertTrue(phases[1]["run_c1"] and phases[1]["run_c2"] and not phases[1]["run_ab"])

    def test_shadow_bench_driver_stderr_drain_cmd_check_and_timeout_restart(self) -> None:
        import subprocess
        from runtime_client import ShadowBenchDriver

        # Exercise ShadowBenchDriver with a lightweight Python mock process emitting stderr noise,
        # mismatched cmd, and clean quit to prove zero stderr deadlock and strict cmd correlation.
        script = (
            "import json, sys\n"
            "for line in sys.stdin:\n"
            "    req = json.loads(line)\n"
            "    cmd = req.get('cmd')\n"
            "    if cmd == 'noise':\n"
            "        for i in range(80):\n"
            "            sys.stderr.write(f'stderr_line_{i}\\n')\n"
            "        sys.stderr.flush()\n"
            "        print(json.dumps({'ok': True, 'cmd': 'noise'}), flush=True)\n"
            "    elif cmd == 'mismatch':\n"
            "        print(json.dumps({'ok': True, 'cmd': 'wrong_cmd'}), flush=True)\n"
            "    elif cmd == 'quit':\n"
            "        print(json.dumps({'ok': True, 'cmd': 'quit'}), flush=True)\n"
            "        break\n"
        )
        drv = ShadowBenchDriver(Path(sys.executable), default_timeout_sec=5.0)
        drv.proc = subprocess.Popen(
            [sys.executable, "-B", "-X", "utf8", "-c", script],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            shell=False,
        )
        import threading
        import queue

        drv._stdout_queue = queue.Queue()
        drv._reader_thread = threading.Thread(target=drv._read_stdout_loop, daemon=True)
        drv._stderr_thread = threading.Thread(target=drv._read_stderr_loop, daemon=True)
        drv._reader_thread.start()
        drv._stderr_thread.start()
        try:
            rep = drv.send_command({"cmd": "noise"}, timeout_sec=5.0)
            self.assertTrue(rep["ok"])
            with self.assertRaises(RuntimeError):
                drv.send_command({"cmd": "mismatch"}, timeout_sec=5.0)
        finally:
            drv.close()
        self.assertLessEqual(len(drv.recent_stderr()), 64)


class CrossOsPathAndPiiTests(unittest.TestCase):
    """Anti-false-green regression tests for OS-independent path parsing, PII audit, and probes."""

    def test_extract_safe_basename_cross_os_exhaustive_and_pathlib_independent(self) -> None:
        import ast
        import inspect
        import os
        from unittest import mock

        import env_probe
        import runtime_client
        from env_probe import extract_safe_basename

        positive_cases = [
            (r"C:\Users\aliceuser\models\demo.gguf", "demo.gguf"),
            ("/home/aliceuser/models/demo.gguf", "demo.gguf"),
            ("/Users/aliceuser/models/demo.gguf", "demo.gguf"),
            ("/root/demo.gguf", "demo.gguf"),
            (r"D:\shared/models\sub/demo.gguf", "demo.gguf"),
            (r"\\?\C:\Users\aliceuser\models\demo.gguf", "demo.gguf"),
            (r"\\?\UNC\fileserver\share\dir\demo.gguf", "demo.gguf"),
            ("C:demo.gguf", "demo.gguf"),
            (r"C:sub\demo.gguf", "demo.gguf"),
            (r"\\fileserver\share\dir\demo.gguf", "demo.gguf"),
            (r"\\fileserver\share\demo.gguf", "demo.gguf"),
            ("//fileserver/share/demo.gguf", "demo.gguf"),
            (r"C:\\Users\\aliceuser\\models\\demo.gguf", "demo.gguf"),
            ("apps/liminika/models/demo.gguf", "demo.gguf"),
            (r"apps\liminika\models\demo.gguf", "demo.gguf"),
            (r"C:\Users\aliceuser\models\My Model (Q4).gguf", "My Model (Q4).gguf"),
            ("demo.gguf", "demo.gguf"),
        ]
        negative_cases = [
            r"\\fileserver\share",
            "\\\\fileserver\\share\\",
            r"\\fileserver\share\\",
            r"\\fileserver",
            r"\\?\UNC\fileserver\share",
            "\\\\?\\UNC\\fileserver\\share\\",
            "//fileserver/share",
            r"\\.\pipe\secret",
            r"\\.\C:\Users\aliceuser\demo.gguf",
            r"\\?\C:",
            "\\\\?\\C:\\",
            r"\\?\C:demo.gguf",
            r"\\?\Volume{12345678-1234-1234-1234-1234567890ab}\demo.gguf",
            "C:\\Users\\aliceuser\\",
            r"C:\Users\aliceuser\\",
            "/home/aliceuser/",
            "/Users/aliceuser/",
            "/root/",
            r"C:\Users\aliceuser",
            r"C:Users\aliceuser",
            "/home/aliceuser",
            "/Users/aliceuser",
            "/root",
            "~aliceuser",
            "C:",
            "C:\\",
            "C:/",
            "/",
            ".",
            "..",
            r"C:\Users\aliceuser\..",
            "../demo.gguf",
            "a/../b.gguf",
            "",
            "   ",
            "demo\x00.gguf",
            "demo\n.gguf",
            "demo\r.gguf",
            "demo\u202e.gguf",
            "\ufeffdemo.gguf",
            "file:///home/aliceuser/demo.gguf",
            "file://fileserver/share",
            r"C:\Users\aliceuser\CON.gguf",
            "/tmp/NUL.txt",
            "COM1",
            "demo.gguf.",
            "demo.gguf ",
            r"\/fileserver/share/demo.gguf",
            r"/\fileserver\share\demo.gguf",
            "C::demo.gguf",
        ]

        # Runtime structural proof: neither extract_safe_basename nor sanitize_server_props may
        # invoke pathlib.Path or os.path (preventing Windows-only false green on POSIX CI).
        def _forbid(*_a: object, **_kw: object) -> object:
            raise AssertionError("must not depend on host OS pathlib.Path or os.path")

        with (
            mock.patch.object(env_probe, "Path", side_effect=_forbid),
            mock.patch.object(runtime_client, "Path", side_effect=_forbid),
            mock.patch.object(os.path, "basename", side_effect=_forbid),
            mock.patch.object(os.path, "dirname", side_effect=_forbid),
            mock.patch.object(os.path, "split", side_effect=_forbid),
            mock.patch.object(os.path, "normpath", side_effect=_forbid),
        ):
            for raw, expected in positive_cases:
                self.assertEqual(extract_safe_basename(raw), expected, raw)
            for bad in negative_cases:
                self.assertIsNone(extract_safe_basename(bad), repr(bad))
            props = sanitize_server_props(
                {
                    "total_slots": 1,
                    "model_alias": r"C:\Users\aliceuser\models\demo.gguf",
                    "model_path": r"\\?\C:\Users\aliceuser\models\demo.gguf",
                    "build_info": "b13729",
                }
            )
            self.assertEqual(props["model_filename"], "demo.gguf")
            self.assertEqual(props["model_alias"], "demo.gguf")

        # AST structural proof: zero Path / os.path references inside extract_safe_basename or
        # sanitize_server_props.
        for fn in (extract_safe_basename, sanitize_server_props):
            tree = ast.parse(inspect.getsource(fn))
            names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
            attrs = {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)}
            self.assertNotIn("Path", names, fn.__name__)
            self.assertNotIn("os", names, fn.__name__)
            self.assertNotIn("basename", attrs, fn.__name__)

    def test_pii_audit_and_props_sanitization_comprehensive_3os(self) -> None:
        import os
        from unittest import mock
        import env_probe

        isolated_env = {
            "USERNAME": "synthuser99",
            "USER": "synthuser99",
            "LOGNAME": "synthuser99",
            "COMPUTERNAME": "synthbox99",
            "USERDOMAIN": "synthdom99",
        }
        leak_vectors = {
            "win_abs": r"C:\Users\aliceuser\models\demo.gguf",
            "win_verbatim": r"\\?\C:\Users\aliceuser\models\demo.gguf",
            "win_verbatim_unc": r"\\?\UNC\fileserver\share\demo.gguf",
            "win_device": r"\\.\pipe\secret",
            "unc_bs": r"\\fileserver\share\demo.gguf",
            "unc_fs": "//fileserver/share/demo.gguf",
            "win_drive_rel": "C:rel",
            "win_drive_file": "C:demo.gguf",
            "win_mixed": r"D:\shared/models\demo.gguf",
            "win_double_bs": r"C:\\Users\\aliceuser\\demo.gguf",
            "unc_double_bs": r"\\\\fileserver\\share\\demo.gguf",
            "win_root_rel": r"\Users\aliceuser\demo.gguf",
            "unix_home": "/home/aliceuser/demo.gguf",
            "unix_users_mixed": "/users/aliceuser/demo.gguf",
            "unix_home_upper": "/HOME/aliceuser/demo.gguf",
            "unix_root": "/root/secret.gguf",
            "tilde_self": "~/models/demo.gguf",
            "tilde_user": "~aliceuser/models/demo.gguf",
            "file_uri_unix": "file:///tmp/demo.gguf",
            "file_uri_unc": "FILE://fileserver/share/demo.gguf",
        }
        for label, vector in leak_vectors.items():
            hits = audit_pii_free({"field": vector})
            self.assertGreaterEqual(len(hits), 1, f"missed PII vector {label}: {vector!r}")

        # Containers (dict keys, tuples, sets) must all be scanned.
        self.assertGreaterEqual(len(audit_pii_free({r"\\fileserver\share\x": 1})), 1)
        self.assertGreaterEqual(len(audit_pii_free({"items": ("ok", "file:///etc/hosts")})), 1)
        self.assertGreaterEqual(len(audit_pii_free({"items": {"ok", "C:rel"}})), 1)

        # Negative controls: clean portable strings & 4-part version keys must not false-positive.
        clean = {
            "os_display": "Linux 5.15.167.4-microsoft-standard-WSL2",
            "os_version": "10.0.26100.1",
            "driver_version": "560.94.1.2",
            "python_version": "3.12.9.0",
            "version_output_live": "version: 13729 (a7309679f)",
            "build_info": "b13729-1.2.3.4",
            "host": "127.0.0.1",
            "url": "https://example.com/path/to/spec",
            "license": "MIT OR Apache-2.0",
            "model_filename": "demo.gguf",
            "label": "TrackA:apple_en_forward:anchor:apple",
        }
        with (
            mock.patch.dict(os.environ, isolated_env, clear=False),
            mock.patch.object(env_probe.platform, "node", return_value="synthnode99"),
        ):
            self.assertEqual(audit_pii_free(clean, ["aliceuser", "AliceHost"]), [])

        # Unknown /props keys, path-bearing nested fields, and trailing-slash/UNC model_path
        # must never leak usernames, hostnames, or share names.
        hostile_props = {
            "total_slots": 1,
            "model_alias": "C:\\Users\\aliceuser\\",
            "model_path": r"\\fileserver\share",
            "build_info": r"built at C:\Users\aliceuser\llama.cpp",
            "chat_template_file": "/home/aliceuser/template.jinja",
            "unknown_future_field": r"C:\Users\aliceuser\secret",
            "modalities": {
                "vision": False,
                "audio": False,
                "leaked_path": "/home/aliceuser/mmproj.gguf",
                r"C:\Users\aliceuser\key": True,
            },
            "chat_template_caps": {
                "supports_tools": True,
                "nested": {"bad": "file:///Users/aliceuser/tpl"},
            },
            "default_generation_settings": {
                "n_ctx": 8192,
                "params": {
                    "n_predict": 160,
                    "temperature": 0.0,
                    "seed": 42,
                    "extra_secret": "/home/aliceuser/s",
                },
            },
        }
        sanitized = sanitize_server_props(hostile_props)
        self.assertEqual(sanitized["total_slots"], 1)
        self.assertNotIn("model_alias", sanitized)
        self.assertNotIn("model_filename", sanitized)
        self.assertNotIn("build_info", sanitized)
        self.assertNotIn("chat_template_file", sanitized)
        self.assertNotIn("unknown_future_field", sanitized)
        self.assertEqual(sanitized["modalities"], {"vision": False, "audio": False})
        self.assertEqual(sanitized["chat_template_caps"], {"supports_tools": True, "nested": {}})
        self.assertEqual(sanitized["default_generation_settings"]["n_ctx"], 8192)
        with (
            mock.patch.dict(os.environ, isolated_env, clear=False),
            mock.patch.object(env_probe.platform, "node", return_value="synthnode99"),
        ):
            self.assertEqual(
                audit_pii_free(sanitized, ["aliceuser", "fileserver", "share"]),
                [],
            )

    def test_manifest_pack_path_guards_and_cross_os_probes(self) -> None:
        import json
        import subprocess
        import tempfile
        from unittest import mock

        import env_probe
        from env_probe import (
            probe_cpu_profile,
            probe_engine_version,
            probe_os_profile,
            probe_power_plan,
            probe_ram_mib,
            validate_safe_relative_pack_path,
        )
        from run_bench import (
            _validate_acquisition_manifest,
            parse_args,
            validate_cli_combinations,
        )
        from runtime_client import LlamaServerHandle

        # 1. Acquisition manifest accepts Windows-style, POSIX-style, and mixed model paths
        #    identically across OSes, and fails closed on traversal/directory/UNC entries.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            models_dir = root / "models"
            models_dir.mkdir()
            model_file = models_dir / "demo.gguf"
            model_file.write_bytes(b"GGUF")

            for manifest_rel in (
                r"apps\liminika\models\demo.gguf",
                "apps/liminika/models/demo.gguf",
                r"apps\liminika/models\demo.gguf",
            ):
                mpath = root / "acq.json"
                mpath.write_bytes(
                    json.dumps(
                        {
                            "engine": {"repo": "ggml-org/llama.cpp", "license": "MIT"},
                            "models": [
                                {
                                    "model_id": "demo",
                                    "path": manifest_rel,
                                    "license": "MIT",
                                }
                            ],
                        }
                    ).encode("utf-8")
                )
                _eng, found = _validate_acquisition_manifest(mpath, models_dir, None, None)
                self.assertEqual(found[0]["_resolved_file"], model_file)
                _eng2, found2 = _validate_acquisition_manifest(mpath, None, model_file, None)
                self.assertEqual(found2[0]["_resolved_file"], model_file)

            for bad_rel in (r"C:\Users\aliceuser\\", r"\\fileserver\share", "../evil.gguf"):
                mpath = root / "acq_bad.json"
                mpath.write_bytes(
                    json.dumps(
                        {
                            "engine": {"repo": "ggml-org/llama.cpp", "license": "MIT"},
                            "models": [{"model_id": "bad", "path": bad_rel, "license": "MIT"}],
                        }
                    ).encode("utf-8")
                )
                with self.assertRaises(ValueError):
                    _validate_acquisition_manifest(mpath, models_dir, None, None)

        # 2. Pack relative path validator rejects OS-specific separators, absolutes, and traversal.
        self.assertEqual(validate_safe_relative_pack_path("en/apple_anchor.txt"), ("en", "apple_anchor.txt"))
        for bad_pack in (r"en\apple.txt", "/etc/passwd", r"C:\a.txt", "../a.txt", "en/CON.txt"):
            with self.assertRaises(ValueError):
                validate_safe_relative_pack_path(bad_pack)

        # 3. CLI --run-id traversal/separator guard and blank CSV filter guard.
        for bad_run_id in ("../escape", "a/b", r"a\b", r"C:\bad", "CON", "   "):
            with self.assertRaises(ValueError):
                validate_cli_combinations(parse_args(["--run-id", bad_run_id]))
        with self.assertRaises(ValueError):
            validate_cli_combinations(parse_args(["--models", " , "]))

        # 4. probe_engine_version fails closed on non-zero exit or leaked host path in output.
        fail_proc = subprocess.CompletedProcess(
            args=["llama-server", "--version"],
            returncode=127,
            stdout="",
            stderr="/home/aliceuser/llama-server: error while loading shared libraries",
        )
        with mock.patch.object(env_probe.subprocess, "run", return_value=fail_proc):
            self.assertEqual(probe_engine_version(Path("llama-server")), "unknown")

        leak_proc = subprocess.CompletedProcess(
            args=["llama-server", "--version"],
            returncode=0,
            stdout=r"C:\Users\aliceuser\llama-server build",
            stderr="",
        )
        with mock.patch.object(env_probe.subprocess, "run", return_value=leak_proc):
            self.assertEqual(probe_engine_version(Path("llama-server")), "unknown")

        # 5. Cross-OS mocked platform.system() / release() (WSL2 4-part kernel & macOS).
        import os

        isolated_env = {
            "USERNAME": "synthuser99",
            "USER": "synthuser99",
            "LOGNAME": "synthuser99",
            "COMPUTERNAME": "synthbox99",
            "USERDOMAIN": "synthdom99",
        }
        with (
            mock.patch.dict(os.environ, isolated_env, clear=False),
            mock.patch.object(env_probe.platform, "node", return_value="synthnode99"),
            mock.patch.object(env_probe.platform, "system", return_value="Linux"),
            mock.patch.object(
                env_probe.platform, "release", return_value="5.15.167.4-microsoft-standard-WSL2"
            ),
            mock.patch.object(env_probe.platform, "machine", return_value="x86_64"),
        ):
            prof = probe_os_profile()
            self.assertEqual(prof["os_version"], "5.15.167.4-microsoft-standard-WSL2")
            self.assertEqual(audit_pii_free({"os": prof, "environment": prof["os_display"]}), [])
            self.assertEqual(probe_power_plan(), "not_applicable")

        sysctl_cpu = subprocess.CompletedProcess(
            args=["sysctl"], returncode=0, stdout="Apple M3 Pro\n", stderr=""
        )
        sysctl_ram = subprocess.CompletedProcess(
            args=["sysctl"], returncode=0, stdout=str(36 * 1024 * 1024 * 1024) + "\n", stderr=""
        )
        with mock.patch.object(env_probe.platform, "system", return_value="Darwin"):
            self.assertEqual(probe_power_plan(), "not_applicable")
            with mock.patch.object(env_probe.subprocess, "run", return_value=sysctl_cpu):
                self.assertEqual(probe_cpu_profile()["model"], "Apple M3 Pro")
            with mock.patch.object(env_probe.subprocess, "run", return_value=sysctl_ram):
                self.assertEqual(probe_ram_mib()["ram_total_mib"], 36 * 1024)

        # 6. LlamaServerHandle.start() cleans up log handle and slot_save_dir on Popen failure.
        with tempfile.TemporaryDirectory() as td:
            log_path = Path(td) / "srv.log"
            srv = LlamaServerHandle(Path("missing-bin"), Path("m.gguf"), "demo", log_path)
            created_dirs: list[Path] = []
            orig_mkdtemp = tempfile.mkdtemp

            def _track_mkdtemp(*a: object, **kw: object) -> str:
                d = orig_mkdtemp(*a, **kw)
                created_dirs.append(Path(d))
                return d

            with (
                mock.patch("runtime_client.tempfile.mkdtemp", side_effect=_track_mkdtemp),
                mock.patch("runtime_client.subprocess.Popen", side_effect=FileNotFoundError("no bin")),
            ):
                with self.assertRaises(FileNotFoundError):
                    srv.start()
            self.assertIsNone(srv._log_fh)
            self.assertIsNone(srv.slot_save_dir)
            self.assertEqual(len(created_dirs), 1)
            self.assertFalse(created_dirs[0].exists())


if __name__ == "__main__":
    unittest.main()
