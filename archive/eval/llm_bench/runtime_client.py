# name: archive/eval/llm_bench/runtime_client.py
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Safe cross-OS lifecycle manager for llama-server and shadow_llama_bench."""

from __future__ import annotations

import collections
import http.client
import json
import math
import queue
import shutil
import socket
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

from env_probe import (
    extract_safe_basename,
    find_host_path_violation,
    has_disallowed_control_or_bidi,
)


def allocate_ephemeral_loopback_port() -> int:
    """Bind an ephemeral IPv4 loopback socket to obtain a free local port."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def http_get_loopback_json(port: int, path: str, timeout_sec: float = 5.0) -> tuple[int, Any]:
    """Issue a direct loopback GET bypassing system HTTP proxies via http.client."""
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout_sec)
    try:
        conn.request("GET", path, headers={"Host": f"127.0.0.1:{port}", "Connection": "close"})
        resp = conn.getresponse()
        body = resp.read()
        status = int(resp.status)
        if not body:
            return status, None
        try:
            return status, json.loads(body.decode("utf-8", errors="replace"))
        except json.JSONDecodeError:
            return status, body.decode("utf-8", errors="replace")
    finally:
        conn.close()


def invoke_driver_resolve_env(
    driver_bin: Path,
    *,
    config: str | None = None,
    home_dir: str | None = None,
    data_dir: str | None = None,
    state_dir: str | None = None,
    models_dir: str | None = None,
    model_path: str | None = None,
    inference_bin: str | None = None,
    cwd: Path | None = None,
    timeout_sec: float = 15.0,
) -> dict[str, Any]:
    """Invoke shadow_llama_bench --resolve-env as the single Rust SSOT for LMNK_* paths."""
    args = [str(driver_bin), "--resolve-env"]
    flag_pairs = (
        ("--config", config),
        ("--home-dir", home_dir),
        ("--data-dir", data_dir),
        ("--state-dir", state_dir),
        ("--models-dir", models_dir),
        ("--model-path", model_path),
        ("--inference-bin", inference_bin),
    )
    for flag, value in flag_pairs:
        if value is not None:
            args.extend([flag, value])

    proc = subprocess.run(
        args,
        cwd=str(cwd) if cwd is not None else None,
        capture_output=True,
        timeout=timeout_sec,
        shell=False,
        check=False,
    )
    raw_out = proc.stdout.decode("utf-8", errors="replace").strip()
    if not raw_out:
        raw_err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(
            f"driver --resolve-env exited with code {proc.returncode}: {raw_err or 'empty_output'}"
        )
    first_line = raw_out.splitlines()[0]
    try:
        parsed = json.loads(first_line)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"driver --resolve-env returned invalid JSON: {exc}") from exc
    if proc.returncode != 0 or not parsed.get("ok"):
        err_msg = parsed.get("error", f"exit_code_{proc.returncode}")
        raise RuntimeError(f"driver --resolve-env rejected configuration: {err_msg}")
    if "resolved_paths" not in parsed or "redacted_view" not in parsed:
        raise RuntimeError("driver --resolve-env missing resolved_paths or redacted_view")
    return parsed


_MAX_PROPS_NESTING_DEPTH: int = 4
_DROP_SENTINEL = object()


def _sanitize_props_value(value: Any, depth: int = 0) -> Any:
    """Recursively keep strictly Positive-Only JSON primitives free of host paths."""
    if depth > _MAX_PROPS_NESTING_DEPTH:
        return _DROP_SENTINEL
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else _DROP_SENTINEL
    if isinstance(value, str):
        if has_disallowed_control_or_bidi(value) or find_host_path_violation(value) is not None:
            return _DROP_SENTINEL
        return value
    if isinstance(value, dict):
        cleaned: dict[str, Any] = {}
        for k, v in value.items():
            if not isinstance(k, str):
                continue
            if has_disallowed_control_or_bidi(k) or find_host_path_violation(k) is not None:
                continue
            sv = _sanitize_props_value(v, depth + 1)
            if sv is not _DROP_SENTINEL:
                cleaned[k] = sv
        return cleaned
    if isinstance(value, list):
        items = []
        for item in value:
            sv = _sanitize_props_value(item, depth + 1)
            if sv is not _DROP_SENTINEL:
                items.append(sv)
        return items
    return _DROP_SENTINEL


def sanitize_server_props(raw_props: Any) -> dict[str, Any]:
    """Extract strictly Positive-Only technical fields from llama-server /props OS-agnostically."""
    if not isinstance(raw_props, dict):
        return {}
    out: dict[str, Any] = {}

    total_slots = raw_props.get("total_slots")
    if isinstance(total_slots, int) and not isinstance(total_slots, bool):
        out["total_slots"] = total_slots

    raw_alias = raw_props.get("model_alias")
    if isinstance(raw_alias, str) and not has_disallowed_control_or_bidi(raw_alias):
        if find_host_path_violation(raw_alias) is not None or "/" in raw_alias or "\\" in raw_alias:
            safe_alias = extract_safe_basename(raw_alias)
            if safe_alias is not None:
                out["model_alias"] = safe_alias
        elif raw_alias.strip():
            out["model_alias"] = raw_alias

    raw_build = raw_props.get("build_info")
    if (
        isinstance(raw_build, str)
        and raw_build.strip()
        and not has_disallowed_control_or_bidi(raw_build)
        and find_host_path_violation(raw_build) is None
    ):
        out["build_info"] = raw_build

    for nested_key in ("modalities", "chat_template_caps"):
        if nested_key in raw_props:
            cleaned = _sanitize_props_value(raw_props[nested_key], depth=0)
            if cleaned is not _DROP_SENTINEL:
                out[nested_key] = cleaned

    raw_model_path = raw_props.get("model_path")
    if isinstance(raw_model_path, str):
        safe_name = extract_safe_basename(raw_model_path)
        if safe_name is not None:
            out["model_filename"] = safe_name

    dgs = raw_props.get("default_generation_settings")
    if isinstance(dgs, dict):
        raw_ctx = dgs.get("n_ctx")
        clean_ctx = raw_ctx if isinstance(raw_ctx, int) and not isinstance(raw_ctx, bool) else None
        raw_params = dgs.get("params")
        clean_params: dict[str, Any] = {}
        if isinstance(raw_params, dict):
            for k in ("n_predict", "seed"):
                v = raw_params.get(k)
                clean_params[k] = v if isinstance(v, int) and not isinstance(v, bool) else None
            temp = raw_params.get("temperature")
            clean_params["temperature"] = (
                temp
                if isinstance(temp, (int, float))
                and not isinstance(temp, bool)
                and math.isfinite(float(temp))
                else None
            )
        out["default_generation_settings"] = {
            "n_ctx": clean_ctx,
            "params": clean_params,
        }
    return out


class LlamaServerHandle:
    """Managed llama-server process bound to an ephemeral IPv4 loopback port."""

    def __init__(
        self,
        inference_bin: Path,
        model_path: Path,
        model_alias: str,
        log_path: Path,
        *,
        ctx_size: int = 8192,
        n_gpu_layers: int = 99,
        parallel: int = 1,
        startup_timeout_sec: float = 90.0,
    ) -> None:
        self.inference_bin = inference_bin
        self.model_path = model_path
        self.model_alias = model_alias
        self.log_path = log_path
        self.ctx_size = ctx_size
        self.n_gpu_layers = n_gpu_layers
        self.parallel = parallel
        self.startup_timeout_sec = startup_timeout_sec

        self.port: int = 0
        self.slot_save_dir: Path | None = None
        self.proc: subprocess.Popen[bytes] | None = None
        self._log_fh: Any = None
        self.normalized_launch_flags: list[str] = []
        self.props: dict[str, Any] = {}

    def build_launch_args(self) -> tuple[list[str], list[str]]:
        """Build raw launch arguments and PII-free normalized launch flags."""
        args = [
            str(self.inference_bin),
            "--model",
            str(self.model_path),
            "--alias",
            self.model_alias,
            "--host",
            "127.0.0.1",
            "--port",
            str(self.port),
            "--ctx-size",
            str(self.ctx_size),
            "--no-context-shift",
            "--n-gpu-layers",
            str(self.n_gpu_layers),
            "--parallel",
            str(self.parallel),
            "--slots",
            "--slot-save-path",
            str(self.slot_save_dir),
            "--cache-ram",
            "0",
            "--jinja",
            "--no-ui",
        ]
        normalized = [
            "--alias",
            self.model_alias,
            "--host",
            "127.0.0.1",
            "--port",
            "<ephemeral>",
            "--ctx-size",
            str(self.ctx_size),
            "--no-context-shift",
            "--n-gpu-layers",
            str(self.n_gpu_layers),
            "--parallel",
            str(self.parallel),
            "--slots",
            "--slot-save-path",
            "<ephemeral_tmp>",
            "--cache-ram",
            "0",
            "--jinja",
            "--no-ui",
        ]
        return args, normalized

    def start(self) -> None:
        """Launch llama-server and wait until /health returns 200 and /props responds."""
        self.port = allocate_ephemeral_loopback_port()
        try:
            self.slot_save_dir = Path(tempfile.mkdtemp(prefix="lmnk_slots_"))
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            self._log_fh = self.log_path.open("wb")

            args, normalized = self.build_launch_args()
            self.normalized_launch_flags = normalized

            self.proc = subprocess.Popen(
                args,
                stdin=subprocess.DEVNULL,
                stdout=self._log_fh,
                stderr=subprocess.STDOUT,
                shell=False,
            )
            self._wait_ready()
        except Exception:
            self.close()
            raise

    def _wait_ready(self) -> None:
        deadline = time.monotonic() + self.startup_timeout_sec
        last_err = "startup_timeout"
        while time.monotonic() < deadline:
            if self.proc is not None and self.proc.poll() is not None:
                raise RuntimeError(f"llama-server exited prematurely with code {self.proc.returncode}")
            try:
                status, _ = http_get_loopback_json(self.port, "/health", timeout_sec=2.0)
                if status == 200:
                    p_status, raw_props = http_get_loopback_json(self.port, "/props", timeout_sec=5.0)
                    if p_status == 200:
                        self.props = sanitize_server_props(raw_props)
                    return
                last_err = f"health_status_{status}"
            except (OSError, http.client.HTTPException) as exc:
                last_err = f"{type(exc).__name__}"
            time.sleep(0.25)
        raise TimeoutError(f"llama-server failed to become ready: {last_err}")

    def close(self) -> None:
        """Terminate llama-server reliably and remove temporary slot-save directory."""
        if self.proc is not None:
            try:
                if self.proc.poll() is None:
                    self.proc.terminate()
                    try:
                        self.proc.wait(timeout=8.0)
                    except subprocess.TimeoutExpired:
                        self.proc.kill()
                        self.proc.wait(timeout=5.0)
            finally:
                self.proc = None
        if self._log_fh is not None:
            try:
                self._log_fh.close()
            finally:
                self._log_fh = None
        if self.slot_save_dir is not None:
            shutil.rmtree(self.slot_save_dir, ignore_errors=True)
            self.slot_save_dir = None

    def __enter__(self) -> LlamaServerHandle:
        self.start()
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        self.close()


class ShadowBenchDriver:
    """Managed BOM-free UTF-8 JSON-Lines client for shadow_llama_bench."""

    def __init__(self, driver_bin: Path, default_timeout_sec: float = 105.0) -> None:
        self.driver_bin = driver_bin
        self.default_timeout_sec = default_timeout_sec
        self.proc: subprocess.Popen[bytes] | None = None
        self._stdout_queue: queue.Queue[str | None] = queue.Queue()
        self._reader_thread: threading.Thread | None = None
        self._stderr_thread: threading.Thread | None = None
        self._stderr_tail: collections.deque[str] = collections.deque(maxlen=64)

    def start(self) -> None:
        """Launch shadow_llama_bench with binary pipes and continuous stderr draining."""
        self.proc = subprocess.Popen(
            [str(self.driver_bin)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            shell=False,
        )
        self._stdout_queue = queue.Queue()
        self._stderr_tail.clear()
        self._reader_thread = threading.Thread(target=self._read_stdout_loop, daemon=True)
        self._stderr_thread = threading.Thread(target=self._read_stderr_loop, daemon=True)
        self._reader_thread.start()
        self._stderr_thread.start()

    def restart(self) -> None:
        """Safely tear down and restart shadow_llama_bench to prevent protocol desync."""
        self.close()
        self.start()

    def recent_stderr(self) -> list[str]:
        """Return bounded tail lines drained from driver stderr for failure diagnostics."""
        return list(self._stderr_tail)

    def _read_stdout_loop(self) -> None:
        proc = self.proc
        if proc is None or proc.stdout is None:
            self._stdout_queue.put(None)
            return
        try:
            while True:
                raw_line = proc.stdout.readline()
                if not raw_line:
                    break
                self._stdout_queue.put(raw_line.decode("utf-8", errors="replace").strip())
        except (OSError, ValueError):
            pass
        finally:
            self._stdout_queue.put(None)

    def _read_stderr_loop(self) -> None:
        proc = self.proc
        if proc is None or proc.stderr is None:
            return
        try:
            while True:
                raw_line = proc.stderr.readline()
                if not raw_line:
                    break
                text = raw_line.decode("utf-8", errors="replace").rstrip()
                if text:
                    self._stderr_tail.append(text[:256])
        except (OSError, ValueError):
            pass

    def send_command(self, payload: dict[str, Any], timeout_sec: float | None = None) -> dict[str, Any]:
        """Send one BOM-free UTF-8 JSON line, verify cmd correlation, and parse the reply."""
        if self.proc is None or self.proc.stdin is None:
            raise RuntimeError("driver_not_started")
        if self.proc.poll() is not None:
            tail = " | ".join(list(self._stderr_tail)[-5:])
            raise RuntimeError(
                f"driver_exited_with_code_{self.proc.returncode}"
                + (f": {tail}" if tail else "")
            )

        expected_cmd = payload.get("cmd")
        line_bytes = (json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n").encode(
            "utf-8"
        )
        if line_bytes.startswith(b"\xef\xbb\xbf"):
            raise ValueError("driver_request_bom_forbidden")
        self.proc.stdin.write(line_bytes)
        self.proc.stdin.flush()

        wait_sec = timeout_sec if timeout_sec is not None else self.default_timeout_sec
        try:
            reply = self._stdout_queue.get(timeout=wait_sec)
        except queue.Empty as exc:
            raise TimeoutError(f"driver_command_timeout_{expected_cmd or 'unknown'}") from exc
        if reply is None:
            code = self.proc.poll()
            tail = " | ".join(list(self._stderr_tail)[-5:])
            raise RuntimeError(
                f"driver_eof_unexpected_code_{code}" + (f": {tail}" if tail else "")
            )
        parsed = json.loads(reply)
        if not isinstance(parsed, dict):
            raise RuntimeError("driver_reply_not_object")
        reply_cmd = parsed.get("cmd")
        if expected_cmd is not None and reply_cmd is not None and reply_cmd != expected_cmd:
            raise RuntimeError(
                f"driver_cmd_mismatch: expected={expected_cmd} got={reply_cmd}"
            )
        return parsed

    def close(self) -> None:
        """Send quit, wait with bounded deadline, and kill if still alive."""
        proc = self.proc
        if proc is None:
            return
        try:
            if proc.poll() is None:
                try:
                    self.send_command({"cmd": "quit"}, timeout_sec=5.0)
                except (OSError, ValueError, RuntimeError, TimeoutError, json.JSONDecodeError):
                    pass
                try:
                    proc.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    proc.terminate()
                    try:
                        proc.wait(timeout=5.0)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait(timeout=5.0)
        finally:
            for stream in (proc.stdin, proc.stdout, proc.stderr):
                if stream is not None:
                    try:
                        stream.close()
                    except OSError:
                        pass
            for thr in (self._reader_thread, self._stderr_thread):
                if thr is not None and thr.is_alive():
                    thr.join(timeout=1.0)
            self._reader_thread = None
            self._stderr_thread = None
            self.proc = None

    def __enter__(self) -> ShadowBenchDriver:
        self.start()
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        self.close()
