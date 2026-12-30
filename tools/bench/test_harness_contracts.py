# name: tools/bench/test_harness_contracts.py
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Offline contract regression tests for top_logprobs isolation and nominal diag host axis."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

BENCH_DIR = Path(__file__).resolve().parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

from diag import NOMINAL_DIAG_HOST_AXIS, run_lacuna_unobserved_diag  # noqa: E402
from packs import TrackACase, TrackBSession  # noqa: E402
import run_bench  # noqa: E402
from track_c import run_track_c_stage  # noqa: E402


class _RecordingDriver:
    """Deterministic in-memory stand-in for ShadowBenchDriver recording all sent commands."""

    def __init__(self) -> None:
        self.commands: list[dict[str, Any]] = []

    def send_command(self, cmd: dict[str, Any], timeout_sec: float = 30.0) -> dict[str, Any]:
        del timeout_sec
        self.commands.append(dict(cmd))
        name = cmd["cmd"]
        if name in ("reset", "erase_slot", "reset_retained", "retained_append", "retained_flush"):
            return {"ok": True, "cmd": name}
        if name == "verify_replay":
            return {
                "ok": True,
                "cmd": "verify_replay",
                "matched": True,
                "steps_checked": 2,
                "first_divergence_step": None,
            }
        if name == "turn":
            top_lp = cmd.get("top_logprobs")
            return {
                "ok": True,
                "cmd": "turn",
                "top_logprobs": top_lp if isinstance(top_lp, int) else 0,
                "text": "Orchard fruit cold storage harvest overview.",
                "telemetry": {
                    "elapsed_ms": 11,
                    "runtime_committed": bool(cmd.get("commit_runtime")),
                    "server_truncated": False,
                },
            }
        raise AssertionError(f"unexpected command: {name}")


def _sample_suite() -> dict[str, Any]:
    case = TrackACase(
        case_id="case_sample_en",
        topic_id="orchard",
        lang="en",
        direction="forward",
        system_prompt="Respond concisely.",
        question="Summarize cold storage.",
        anchor_path="en/anchor.txt",
        pull_path="en/pull.txt",
        deny_path="en/deny.txt",
        anchor_text="Orchard harvest cold storage.",
        pull_text="Fruit crates and humidity.",
        deny_text="Silicon hardware devices.",
        anchor_terms=("orchard",),
        pull_terms=("fruit",),
        deny_direct_terms=("silicon",),
        deny_ecosystem_terms=("hardware",),
    )
    sess = TrackBSession(
        session_id="sess_sample_en",
        topic_id="orchard",
        lang="en",
        system_prompt="Respond concisely.",
        anchor_path="en/anchor.txt",
        anchor_text="Orchard harvest cold storage.",
        initial_pull_path="en/pull.txt",
        initial_pull_text="Fruit crates and humidity.",
        initial_deny_path="en/deny.txt",
        initial_deny_text="Silicon hardware devices.",
        turns=(
            {"turn_index": 1, "flipped": False, "question": "Turn one summary."},
            {"turn_index": 2, "flipped": True, "question": "Turn two summary."},
        ),
        anchor_terms=("orchard",),
        initial_pull_terms=("fruit",),
        initial_deny_direct_terms=("silicon",),
        initial_deny_ecosystem_terms=("hardware",),
        flipped_pull_terms=("silicon",),
        flipped_deny_direct_terms=("fruit",),
        flipped_deny_ecosystem_terms=("crates",),
    )
    return {
        "track_a": [case],
        "track_b": [sess],
        "stage1b_neutral_headers": {
            "en": {
                "anchor": "Background",
                "pull": "Focus",
                "deny": "Avoid",
                "question": "Question",
            }
        },
        "whitebear_negation_markers": {"en": ("avoid", "not")},
    }


class TopLogprobsOptInContractTests(unittest.TestCase):
    """Verify non-arbiter turns always transmit explicit top_logprobs=0 and never invert A/B."""

    def test_build_turn_command_defaults_zero_and_rejects_out_of_range(self) -> None:
        cmd = run_bench._build_turn_command(
            model_alias="mock",
            stage="1a",
            system_prompt="sys",
            user_prompt="usr",
            max_tokens=32,
            seed=42,
            temperature_milli=0,
            commit_runtime=False,
            now_unix_sec=1_000,
            host_axis={},
        )
        self.assertIn("top_logprobs", cmd)
        self.assertEqual(cmd["top_logprobs"], 0)
        with self.assertRaises(ValueError):
            run_bench._build_turn_command(
                model_alias="mock",
                stage="2_arb",
                system_prompt="sys",
                user_prompt="usr",
                max_tokens=32,
                seed=42,
                temperature_milli=0,
                commit_runtime=False,
                now_unix_sec=1_000,
                host_axis={},
                use_arbiter=True,
                top_logprobs=21,
            )

    def test_warmup_and_track_a_b_enforce_zero_on_non_arbiter_and_exact_arbiter_value(self) -> None:
        suite = _sample_suite()
        warm_driver = _RecordingDriver()
        warm_info = run_bench._run_warmup(warm_driver, "mock", {})
        self.assertTrue(warm_info["ok"])
        self.assertEqual(warm_info["top_logprobs_requested"], 0)
        self.assertEqual(warm_info["top_logprobs_effective"], 0)
        warm_turns = [c for c in warm_driver.commands if c["cmd"] == "turn"]
        self.assertEqual(len(warm_turns), 1)
        self.assertEqual(warm_turns[0]["top_logprobs"], 0)

        for arb_lp in (0, 5):
            with (
                mock.patch.object(run_bench, "probe_gpu_snapshot", return_value={"available": False}),
                mock.patch.object(
                    run_bench,
                    "probe_ram_mib",
                    return_value={
                        "ram_total_mib": None,
                        "ram_used_mib": None,
                        "ram_avail_mib": None,
                    },
                ),
            ):
                drv_a = _RecordingDriver()
                ndjson_a: list[dict[str, Any]] = []
                rec_a = run_bench._run_track_a_for_model(
                    drv_a,  # type: ignore[arg-type]
                    "mock",
                    suite,
                    stages=("1a", "1b", "2", "2_arb"),
                    max_tokens=32,
                    seed=42,
                    temperature_milli=0,
                    turn_timeout_sec=10.0,
                    evaluation_tier="base_vanilla",
                    arbiter_top_logprobs=arb_lp,
                    configure_payload={"cmd": "configure"},
                    ndjson_sink=ndjson_a,
                )
                turns_a = [c for c in drv_a.commands if c["cmd"] == "turn"]
                self.assertEqual(len(turns_a), 4)
                for cmd, rec in zip(turns_a, rec_a):
                    expected_lp = arb_lp if rec["stage"] == "2_arb" else 0
                    self.assertIn("top_logprobs", cmd)
                    self.assertEqual(cmd["top_logprobs"], expected_lp)
                    self.assertEqual(bool(cmd["use_arbiter"]), rec["stage"] == "2_arb")
                    self.assertEqual(rec["top_logprobs_requested"], expected_lp)
                    self.assertEqual(rec["top_logprobs_effective"], expected_lp)

                drv_b = _RecordingDriver()
                ndjson_b: list[dict[str, Any]] = []
                by_stage_b = run_bench._run_track_b_for_model(
                    drv_b,  # type: ignore[arg-type]
                    "mock",
                    suite,
                    stages=("1b", "2", "2_arb"),
                    max_tokens=32,
                    seed=42,
                    temperature_milli=0,
                    turn_timeout_sec=10.0,
                    evaluation_tier="base_vanilla",
                    arbiter_top_logprobs=arb_lp,
                    configure_payload={"cmd": "configure"},
                    ndjson_sink=ndjson_b,
                )
                turns_b = [c for c in drv_b.commands if c["cmd"] == "turn"]
                self.assertEqual(len(turns_b), 6)
                for stg, sess_list in by_stage_b.items():
                    expected_lp = arb_lp if stg == "2_arb" else 0
                    for turn_rec in sess_list[0]["turns"]:
                        self.assertEqual(turn_rec["top_logprobs_requested"], expected_lp)
                        self.assertEqual(turn_rec["top_logprobs_effective"], expected_lp)
                for cmd in turns_b:
                    expected_lp = arb_lp if cmd["use_arbiter"] else 0
                    self.assertEqual(cmd["top_logprobs"], expected_lp)

    def test_track_c_stages_all_transmit_explicit_zero_top_logprobs(self) -> None:
        schedule = [
            {
                "turn_index": 1,
                "event_type": "constraint",
                "kind": "constraint",
                "text": "Policy rule: preserve cold storage.",
                "scope_key": 1,
                "generation": 1,
                "probe": None,
            },
            {
                "turn_index": 2,
                "event_type": "probe",
                "text": "State the active cold storage rule.",
                "scope_key": 1,
                "generation": 1,
                "probe": {
                    "probe_id": "p1",
                    "required_any_terms": ["cold storage"],
                    "forbidden_terms": ["silicon"],
                },
            },
        ]
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            for stage in ("1b-full", "1b-window", "2-retained"):
                drv = _RecordingDriver()
                ndjson_file = tmp_dir / f"{stage}.ndjson"
                res = run_track_c_stage(
                    tier_name="tier1_100t",
                    stage=stage,
                    schedule=schedule,
                    system_prompt="Respond concisely.",
                    model_alias="mock",
                    send_cmd=drv.send_command,
                    ndjson_path=ndjson_file,
                    max_tokens=32,
                    seed=42,
                    temperature_milli=0,
                    evaluation_tier="base_vanilla",
                    resume=False,
                    live_non_probe_turns=True,
                )
                turns = [c for c in drv.commands if c["cmd"] == "turn"]
                self.assertEqual(len(turns), 2, f"expected 2 live turns for {stage}")
                for cmd in turns:
                    self.assertIn("top_logprobs", cmd)
                    self.assertEqual(cmd["top_logprobs"], 0)
                    self.assertIn("use_arbiter", cmd)
                    self.assertIs(cmd["use_arbiter"], False)
                for rec in res["probe_records"]:
                    self.assertEqual(rec["top_logprobs_requested"], 0)
                    self.assertEqual(rec["top_logprobs_effective"], 0)
                ndjson_turns = [
                    json.loads(line)
                    for line in ndjson_file.read_text(encoding="utf-8").splitlines()
                    if line.strip() and json.loads(line).get("record_type") != "stage_replay"
                ]
                self.assertEqual(len(ndjson_turns), 2)
                for rec in ndjson_turns:
                    self.assertEqual(rec["top_logprobs_requested"], 0)
                    self.assertEqual(rec["top_logprobs_effective"], 0)


class DiagNominalHostAxisContractTests(unittest.TestCase):
    """Verify run_lacuna_unobserved_diag isolates nominal comparison from pressured live VRAM."""

    def test_pressured_live_host_axis_does_not_false_fail_lacuna_diag(self) -> None:
        sent_turns: list[dict[str, Any]] = []

        def _realistic_driver(cmd: dict[str, Any]) -> dict[str, Any]:
            name = cmd["cmd"]
            if name in ("reset", "erase_slot"):
                return {"ok": True, "cmd": name}
            if name == "turn":
                sent_turns.append(dict(cmd))
                hr = cmd.get("host_headroom_q7")
                pressured = bool(cmd.get("host_pressured")) or bool(
                    cmd.get("host_ceiling_or_fault")
                )
                contracted = pressured or (hr is not None and int(hr) <= 48)
                return {
                    "ok": True,
                    "cmd": "turn",
                    "top_logprobs": int(cmd.get("top_logprobs", 0)),
                    "text": "Deterministic orchard answer.",
                    "telemetry": {
                        "host_headroom_q7": hr,
                        "budget_contracted": contracted,
                        "pressure_contracted": contracted,
                        "effective_expand_width": 1 if contracted else 4,
                        "effective_expand_depth": 1 if contracted else 4,
                        "stable_prefix_digest": 123456,
                    },
                }
            raise AssertionError(f"unexpected cmd: {name}")

        pressured_live_axis = {
            "host_headroom_q7": 16,
            "host_pressured": True,
            "host_ceiling_or_fault": False,
            "host_device_mem_used_mib": 11_200,
            "host_device_mem_total_mib": 12_282,
        }
        rep = run_lacuna_unobserved_diag(
            _realistic_driver,
            model_alias="mock",
            live_host_axis=pressured_live_axis,
        )
        self.assertTrue(rep["passed"])
        self.assertTrue(rep["effective_expand_width_match"])
        self.assertTrue(rep["effective_expand_depth_match"])
        self.assertTrue(rep["positive_contraction_control"]["passed"])
        self.assertEqual(rep["positive_contraction_control"]["effective_expand_width"], 1)
        self.assertEqual(rep["top_logprobs_requested"], 0)
        self.assertEqual(rep["nominal_host_axis_used"], NOMINAL_DIAG_HOST_AXIS)
        self.assertEqual(rep["live_host_axis_observed"], pressured_live_axis)

        self.assertEqual(len(sent_turns), 3)
        for cmd in sent_turns:
            self.assertIn("top_logprobs", cmd)
            self.assertEqual(cmd["top_logprobs"], 0)
            self.assertIn("use_arbiter", cmd)
            self.assertIs(cmd["use_arbiter"], False)
        self.assertEqual(sent_turns[0]["host_headroom_q7"], 128)
        self.assertFalse(sent_turns[0]["host_pressured"])
        self.assertFalse(sent_turns[0]["host_ceiling_or_fault"])
        self.assertNotIn("host_headroom_q7", sent_turns[1])
        self.assertEqual(sent_turns[2]["host_headroom_q7"], 0)
        self.assertTrue(sent_turns[2]["host_pressured"])
        self.assertTrue(sent_turns[2]["host_ceiling_or_fault"])

        # Negative control: driver ignoring injected pressure must still fail diag.
        def _non_contracting_driver(cmd: dict[str, Any]) -> dict[str, Any]:
            if cmd["cmd"] == "turn":
                return {
                    "ok": True,
                    "cmd": "turn",
                    "top_logprobs": int(cmd.get("top_logprobs", 0)),
                    "text": "Deterministic orchard answer.",
                    "telemetry": {
                        "host_headroom_q7": cmd.get("host_headroom_q7"),
                        "budget_contracted": False,
                        "pressure_contracted": False,
                        "effective_expand_width": 4,
                        "effective_expand_depth": 4,
                        "stable_prefix_digest": 123456,
                    },
                }
            return _realistic_driver(cmd)

        broken = run_lacuna_unobserved_diag(
            _non_contracting_driver,
            model_alias="mock",
            live_host_axis=pressured_live_axis,
        )
        self.assertFalse(broken["passed"])
        self.assertFalse(broken["positive_contraction_control"]["passed"])

    def test_inv09_kl_diag_uses_single_prefix_pass_and_forwards_timeout(self) -> None:
        from diag import run_inv09_kl_diag

        observed_timeouts: list[float] = []

        def _drv(cmd: dict[str, Any]) -> dict[str, Any]:
            if cmd["cmd"] == "erase_slot":
                return {"ok": True, "cmd": "erase_slot"}
            if cmd["cmd"] == "confined_diag_turn":
                return {"ok": True, "cmd": "confined_diag_turn", "slot_erased": True}
            raise AssertionError(f"unexpected cmd: {cmd}")

        def _post(
            _h: str,
            _p: int,
            _path: str,
            payload: dict[str, Any],
            *,
            timeout_sec: float = 30.0,
        ) -> tuple[int, Any]:
            observed_timeouts.append(timeout_sec)
            if "volcanic basalt" in str(payload["prompt"]):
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

        rep = run_inv09_kl_diag(
            _drv,
            host="127.0.0.1",
            port=18081,
            model_alias="mock",
            timeout_sec=75.0,
            post_fn=_post,
        )
        self.assertTrue(rep["passed"])
        # Exactly 5 /completion probes: clean1, clean2, post_confined, prefix_ctrl, unerased_followup.
        self.assertEqual(len(observed_timeouts), 5)
        self.assertEqual(observed_timeouts, [75.0] * 5)

    def test_validate_cli_combinations_rejects_invalid_numeric_flags(self) -> None:
        for bad_argv in (
            ["--max-tokens", "0"],
            ["--temperature-milli", "-1"],
            ["--seed", "-5"],
            ["--turn-timeout-sec", "0"],
        ):
            args = run_bench.parse_args(bad_argv)
            with self.assertRaises(ValueError):
                run_bench.validate_cli_combinations(args)


class OutputDirAndProvenanceContractTests(unittest.TestCase):
    """Verify 3-tier output root precedence, non-overwrite, tracked-repo guard, and PII-zero."""

    def test_three_tier_precedence_and_non_overwrite_guard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            fake_repo = tmp_root / "repo"
            (fake_repo / ".scratch").mkdir(parents=True)
            (fake_repo / "tools" / "bench").mkdir(parents=True)
            ext_cli = tmp_root / "cli_out"
            ext_data = tmp_root / "lmnk_data"
            ext_data.mkdir(parents=True)

            env_os_default = {
                "resolved_paths": {"data_dir": str(ext_data)},
                "redacted_view": {"data_dir": {"origin": "os_default"}},
            }
            env_explicit = {
                "resolved_paths": {"data_dir": str(ext_data)},
                "redacted_view": {"data_dir": {"origin": "env"}},
            }

            # Tier 1: --output-dir overrides explicit data_dir.
            out1, orig1 = run_bench.resolve_output_dir(
                str(ext_cli), env_explicit, fake_repo, "diag", "r1", resume=False
            )
            self.assertEqual(orig1, "cli")
            self.assertEqual(out1, (ext_cli / "diag" / "r1").resolve())

            # Tier 2: explicit data_dir (origin != os_default) routes to <data_dir>/bench/{mode}/{run_id}.
            out2, orig2 = run_bench.resolve_output_dir(
                None, env_explicit, fake_repo, "dev", "r2", resume=False
            )
            self.assertEqual(orig2, "env_data_dir")
            self.assertEqual(out2, (ext_data / "bench" / "dev" / "r2").resolve())

            # Tier 3: os_default falls back to <repo>/.scratch/bench/{mode}/{run_id}.
            out3, orig3 = run_bench.resolve_output_dir(
                None, env_os_default, fake_repo, "eval", "r3", resume=False
            )
            self.assertEqual(orig3, "repo_scratch_default")
            self.assertEqual(out3, (fake_repo / ".scratch" / "bench" / "eval" / "r3").resolve())

            # Relative --output-dir inside .scratch/<subdir> is permitted.
            out_rel, orig_rel = run_bench.resolve_output_dir(
                ".scratch/custom_runs", env_os_default, fake_repo, "diag", "r4", cwd=fake_repo
            )
            self.assertEqual(orig_rel, "cli")
            self.assertEqual(
                out_rel, (fake_repo / ".scratch" / "custom_runs" / "diag" / "r4").resolve()
            )

            # Empty existing run directory is allowed cleanly without --resume.
            empty_run = ext_cli / "diag" / "r_empty"
            empty_run.mkdir(parents=True)
            out_empty, orig_empty = run_bench.resolve_output_dir(
                str(ext_cli), env_explicit, fake_repo, "diag", "r_empty", resume=False
            )
            self.assertEqual(orig_empty, "cli")
            self.assertEqual(out_empty, empty_run.resolve())

            # Existing regular file at run_dir fails closed for BOTH resume=False and resume=True
            # without leaking host paths in the error message.
            file_run = ext_cli / "diag" / "r_file"
            file_run.write_text("existing", encoding="utf-8")
            for res_flag in (False, True):
                with self.assertRaises(FileExistsError) as cm:
                    run_bench.resolve_output_dir(
                        str(ext_cli), env_explicit, fake_repo, "diag", "r_file", resume=res_flag
                    )
                self.assertNotIn(str(tmp_root), str(cm.exception))

            # Non-overwrite guard: existing non-empty run_dir fails closed without --resume.
            out1.mkdir(parents=True)
            (out1 / "summary.json").write_text("{}", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                run_bench.resolve_output_dir(
                    str(ext_cli), env_explicit, fake_repo, "diag", "r1", resume=False
                )
            # Same existing run_dir is permitted with --resume.
            out1_res, _ = run_bench.resolve_output_dir(
                str(ext_cli), env_explicit, fake_repo, "diag", "r1", resume=True
            )
            self.assertEqual(out1_res, out1)

            # Direct resolve_output_dir guards: bad mode and traversal run_id fail closed.
            with self.assertRaises(ValueError):
                run_bench.resolve_output_dir(
                    str(ext_cli), env_explicit, fake_repo, "invalid_mode", "r1"
                )
            for bad_id in ("../escape", "nested/run", r"nested\run", "CON"):
                with self.assertRaises(ValueError, msg=f"must reject run_id={bad_id!r}"):
                    run_bench.resolve_output_dir(
                        str(ext_cli), env_explicit, fake_repo, "diag", bad_id
                    )

            # Tracked directories, sibling .scratch_other prefix, repo root, bare .scratch,
            # and control/BiDi paths fail closed.
            for bad_out in (
                "",
                "   ",
                "bad\x00path",
                "bad\u202epath",
                str(fake_repo),
                str(fake_repo / ".scratch"),
                str(fake_repo / ".scratch_other" / "runs"),
                str(fake_repo / "tools" / "bench"),
                str(fake_repo / "docs"),
                str(fake_repo / "substrate"),
                str(fake_repo / "archive"),
            ):
                with self.assertRaises(ValueError, msg=f"must reject {bad_out!r}"):
                    run_bench.resolve_output_dir(
                        bad_out, env_os_default, fake_repo, "dev", "r_bad", cwd=fake_repo
                    )

            # Cross-drive Windows path (relative_to raises ValueError across drives) is allowed.
            if sys.platform == "win32":
                other_drive = "Z:\\" if fake_repo.resolve().drive.upper() != "Z:" else "Y:\\"
                cross_out, cross_orig = run_bench.resolve_output_dir(
                    f"{other_drive}lmnk_cross_drive_bench",
                    env_os_default,
                    fake_repo,
                    "diag",
                    "r_cross",
                )
                self.assertEqual(cross_orig, "cli")
                self.assertTrue(str(cross_out).upper().startswith(other_drive))


class HonestFailureTelemetryAndPowerPlanTests(unittest.TestCase):
    """Verify honest failed-turn cost aggregation, abort_reason, and ASCII powercfg GUID mapping."""

    def test_failed_turns_preserve_denominator_and_sum_partial_telemetry_honestly(self) -> None:
        from stats import aggregate_track_a_records, aggregate_track_b_sessions, classify_error_code
        from track_c import aggregate_track_c_probes

        self.assertEqual(classify_error_code("Llama(FailClosedAborted)", "arbiter_aborted"), "arbiter_aborted")
        self.assertEqual(classify_error_code("Llama(FailClosedAborted)", None), "arbiter_aborted")

        ta_records = [
            {
                "evaluation_tier": "base_vanilla",
                "error": None,
                "error_kind": None,
                "abort_reason": None,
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
                    "elapsed_ms": 100,
                    "aborted_elapsed_ms": 40,
                    "transient_retry_elapsed_ms": 0,
                    "total_elapsed_ms": 140,
                    "rewinds_performed": 1,
                    "transient_retry_count": 0,
                },
                "partial_telemetry": None,
            },
            {
                "evaluation_tier": "base_vanilla",
                "error": "Llama(FailClosedAborted)",
                "error_kind": "arbiter_aborted",
                "abort_reason": "deny_guard",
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
                "partial_telemetry": {
                    "attempts": 3,
                    "rewinds_performed": 2,
                    "aborted_attempts": 3,
                    "aborted_elapsed_ms": 360,
                    "transient_retry_count": 0,
                    "transient_retry_elapsed_ms": 0,
                    "total_elapsed_ms": 360,
                    "cache_prompt_forced_off": True,
                },
            },
        ]
        agg_a = aggregate_track_a_records(ta_records)
        self.assertEqual(agg_a["pass"]["k"], 1)
        self.assertEqual(agg_a["pass"]["n"], 2)
        self.assertEqual(agg_a["error_total"], 1)
        self.assertEqual(agg_a["error_breakdown"], {"arbiter_aborted": 1})
        self.assertEqual(agg_a["abort_reason_breakdown"], {"deny_guard": 1})
        self.assertEqual(agg_a["rewinds_performed_total"], 3)
        self.assertEqual(agg_a["aborted_elapsed_ms"]["sum"], 400.0)
        self.assertEqual(agg_a["elapsed_ms"]["sum"], 500.0)

        tb_sessions = [
            {
                "verify_replay": {"ok": True, "matched": True},
                "turns": [
                    {
                        "evaluation_tier": "base_vanilla",
                        "turn_index": 1,
                        "error": "Llama(FailClosedAborted)",
                        "error_kind": "arbiter_aborted",
                        "abort_reason": "distributional_collapse",
                        "grade": {"passed": False},
                        "telemetry": None,
                        "partial_telemetry": {
                            "rewinds_performed": 2,
                            "aborted_elapsed_ms": 250,
                            "transient_retry_elapsed_ms": 15,
                            "total_elapsed_ms": 265,
                            "cache_prompt_forced_off": True,
                        },
                    }
                ],
            }
        ]
        agg_b = aggregate_track_b_sessions(tb_sessions)
        t1 = agg_b["per_turn"]["turn_1"]
        self.assertEqual(t1["pass"]["n"], 1)
        self.assertEqual(t1["error_breakdown"], {"arbiter_aborted": 1})
        self.assertEqual(t1["abort_reason_breakdown"], {"distributional_collapse": 1})
        self.assertEqual(t1["rewinds_performed_total"], 2)
        self.assertEqual(t1["aborted_elapsed_ms"]["sum"], 250.0)
        self.assertEqual(t1["elapsed_ms"]["sum"], 265.0)
        self.assertEqual(t1["cache_prompt_forced_off_count"], 1)

        tc_summary = aggregate_track_c_probes(
            [
                {
                    "evaluation_tier": "base_vanilla",
                    "error": "Llama(FailClosedAborted)",
                    "error_kind": "arbiter_aborted",
                    "abort_reason": "repetition_loop",
                    "grade": {"passed": False, "forbidden_leak_count": 0},
                    "telemetry": None,
                    "partial_telemetry": {"aborted_elapsed_ms": 180, "total_elapsed_ms": 180},
                }
            ]
        )
        self.assertEqual(tc_summary["probe_count"], 1)
        self.assertEqual(tc_summary["error_breakdown"], {"arbiter_aborted": 1})
        self.assertEqual(tc_summary["abort_reason_breakdown"], {"repetition_loop": 1})
        self.assertEqual(tc_summary["aborted_elapsed_ms"]["sum"], 180.0)
        self.assertEqual(tc_summary["elapsed_ms"]["sum"], 180.0)

    def test_probe_power_plan_pure_ascii_guid_and_pii_isolation(self) -> None:
        import subprocess
        import env_probe

        # 1. All 4 Microsoft standard GUIDs (lower, upper, and mixed case) map identically
        #    regardless of UTF-8 Japanese, raw CP932, raw CP1252, or corrupted trailing bytes.
        standard_cases = (
            ("381b4222-f694-41f0-9685-ff5bb260df2e", "balanced"),
            ("381B4222-F694-41F0-9685-FF5BB260DF2E", "balanced"),
            ("8c5e7fda-e8bf-4a96-9a85-a6e23a8c635c", "high_performance"),
            ("8C5e7Fda-E8bf-4A96-9A85-a6e23a8c635C", "high_performance"),
            ("a1841308-3541-4fab-bc81-f71556f20b4a", "power_saver"),
            ("e9a42b02-d5df-448d-aa00-03f14749eb61", "ultimate_performance"),
        )
        jp_prefix_utf8 = "\u96fb\u6e90\u8a2d\u5b9a\u306e GUID: ".encode("utf-8")
        jp_plan_utf8 = "\u30d0\u30e9\u30f3\u30b9".encode("utf-8")
        for guid, expected_label in standard_cases:
            guid_bytes = guid.encode("ascii")
            variants = (
                b"Power Scheme GUID: " + guid_bytes + b"  (Balanced)\r\n",
                jp_prefix_utf8 + guid_bytes + b"  (" + jp_plan_utf8 + b")\r\n",
                b"\x93d\x8c\xb9\x90\xdd\x92\xe8\x82\xcc GUID: "
                + guid_bytes
                + b"  (\x83o\x83\x89\x83\x93\x83X)\r\n",
                b"GUID du mode: " + guid_bytes + b"  (\xc9quilibr\xe9)\r\n",
                b"Power Scheme GUID: " + guid_bytes + b"  (\x81\x8d\xff\xfe)\r\n",
            )
            for raw_stdout in variants:
                fake_proc = mock.Mock(returncode=0, stdout=raw_stdout)
                with (
                    mock.patch.object(env_probe.platform, "system", return_value="Windows"),
                    mock.patch.object(env_probe.subprocess, "run", return_value=fake_proc),
                ):
                    result = env_probe.probe_power_plan()
                    self.assertEqual(result, expected_label)
                    self.assertTrue(result.isascii())

        # 2. Unknown valid GUIDs return "custom" and never leak custom display names or GUIDs.
        custom_variants = (
            b"Power Scheme GUID: 11111111-2222-3333-4444-555555555555  (Alice Custom Plan)\r\n",
            b"Power Scheme GUID: AABBCCDD-1122-3344-5566-778899AABBCC  "
            b"(Copy of 381b4222-f694-41f0-9685-ff5bb260df2e)\r\n",
        )
        for raw_custom in custom_variants:
            fake_custom = mock.Mock(returncode=0, stdout=raw_custom)
            with (
                mock.patch.object(env_probe.platform, "system", return_value="Windows"),
                mock.patch.object(env_probe.subprocess, "run", return_value=fake_custom),
            ):
                res = env_probe.probe_power_plan()
                self.assertEqual(res, "custom")
                self.assertNotIn("Alice", res)
                self.assertEqual(env_probe.audit_pii_free({"power_plan": res}, ["Alice"]), [])

        # 3. Missing/malformed GUID, non-zero exit, OSError, and TimeoutExpired fail closed.
        fail_stdouts = (
            b"",
            b"Power Scheme GUID:  (Balanced)\r\n",
            b"Power Scheme GUID: 381b4222-f694-41f0-9685-ff5bb260df2  (Short)\r\n",
            b"\x81\x8d\xff\xfe",
        )
        for raw_bad in fail_stdouts:
            fake_bad = mock.Mock(returncode=0, stdout=raw_bad)
            with (
                mock.patch.object(env_probe.platform, "system", return_value="Windows"),
                mock.patch.object(env_probe.subprocess, "run", return_value=fake_bad),
            ):
                self.assertEqual(env_probe.probe_power_plan(), "unknown")

        nonzero_proc = mock.Mock(
            returncode=1,
            stdout=b"Power Scheme GUID: 381b4222-f694-41f0-9685-ff5bb260df2e  (Balanced)\r\n",
        )
        with (
            mock.patch.object(env_probe.platform, "system", return_value="Windows"),
            mock.patch.object(env_probe.subprocess, "run", return_value=nonzero_proc),
        ):
            self.assertEqual(env_probe.probe_power_plan(), "unknown")

        for exc in (FileNotFoundError("no powercfg"), subprocess.TimeoutExpired("powercfg", 5)):
            with (
                mock.patch.object(env_probe.platform, "system", return_value="Windows"),
                mock.patch.object(env_probe.subprocess, "run", side_effect=exc),
            ):
                self.assertEqual(env_probe.probe_power_plan(), "unknown")

        # 4. Non-Windows platforms return "not_applicable" without spawning subprocesses.
        for non_win in ("Linux", "Darwin", "FreeBSD"):
            with (
                mock.patch.object(env_probe.platform, "system", return_value=non_win),
                mock.patch.object(
                    env_probe.subprocess,
                    "run",
                    side_effect=AssertionError("must not invoke powercfg on non-Windows"),
                ),
            ):
                self.assertEqual(env_probe.probe_power_plan(), "not_applicable")

    def test_tools_bench_has_zero_locale_codepage_or_codecs_mock_debt(self) -> None:
        import ast
        import env_probe

        self.assertFalse(hasattr(env_probe, "decode_console_bytes"))
        self.assertFalse(hasattr(env_probe, "_default_console_fallback_encodings"))

        forbidden_modules = {"locale", "codecs"}
        forbidden_names = {
            "GetConsoleOutputCP",
            "getpreferredencoding",
            "getencoding",
            "decode_console_bytes",
        }
        allowed_decode_encodings = {"utf-8", "ascii"}

        for py_file in sorted(BENCH_DIR.glob("*.py")):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            is_test = py_file.name.startswith("test_")
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".", 1)[0]
                        if top in forbidden_modules:
                            self.fail(f"{py_file.name}:{node.lineno}: forbidden import `{top}`")
                elif isinstance(node, ast.ImportFrom) and node.module:
                    top = node.module.split(".", 1)[0]
                    if top in forbidden_modules:
                        self.fail(f"{py_file.name}:{node.lineno}: forbidden from-import `{top}`")
                if is_test:
                    continue
                if isinstance(node, ast.Attribute) and node.attr in forbidden_names:
                    self.fail(f"{py_file.name}:{node.lineno}: forbidden attribute `{node.attr}`")
                if isinstance(node, ast.Name) and node.id in forbidden_names:
                    self.fail(f"{py_file.name}:{node.lineno}: forbidden identifier `{node.id}`")
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "decode"
                ):
                    enc_node = node.args[0] if node.args else None
                    if enc_node is None:
                        for kw in node.keywords:
                            if kw.arg == "encoding":
                                enc_node = kw.value
                                break
                    if isinstance(enc_node, ast.Constant) and isinstance(enc_node.value, str):
                        if enc_node.value.lower() not in allowed_decode_encodings:
                            self.fail(
                                f"{py_file.name}:{node.lineno}: non-UTF-8/ASCII decode "
                                f"`{enc_node.value}`"
                            )


if __name__ == "__main__":
    unittest.main()
