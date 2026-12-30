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


if __name__ == "__main__":
    unittest.main()
