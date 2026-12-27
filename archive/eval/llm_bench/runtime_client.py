# name: archive/eval/llm_bench/runtime_client.py
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Safe dual lifecycle manager for llama-server.exe and shadow_llama_bench.exe."""

from __future__ import annotations

import http.client
import json
import queue
import shutil
import socket
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any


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


def sanitize_server_props(raw_props: Any) -> dict[str, Any]:
    """Extract strictly Positive-Only technical fields from llama-server /props."""
    if not isinstance(raw_props, dict):
        return {}
    out: dict[str, Any] = {}
    for key in (
        "total_slots",
        "model_alias",
        "build_info",
        "modalities",
        "chat_template_caps",
    ):
        if key in raw_props:
            out[key] = raw_props[key]
    if isinstance(raw_props.get("model_path"), str):
        out["model_filename"] = Path(raw_props["model_path"]).name
    dgs = raw_props.get("default_generation_settings")
    if isinstance(dgs, dict):
        out["default_generation_settings"] = {
            "n_ctx": dgs.get("n_ctx"),
            "params": {
                k: dgs.get("params", {}).get(k)
                for k in ("n_predict", "temperature", "seed")
                if isinstance(dgs.get("params"), dict)
            },
        }
    return out


class LlamaServerHandle:
    """Managed llama-server.exe process bound to an ephemeral loopback port."""

    def __init__(
        self,
        server_exe: Path,
        model_path: Path,
        model_alias: str,
        log_path: Path,
        *,
        ctx_size: int = 8192,
        n_gpu_layers: int = 99,
        parallel: int = 1,
        startup_timeout_sec: float = 90.0,
    ) -> None:
        self.server_exe = server_exe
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

    def start(self) -> None:
        """Launch llama-server.exe and wait until /health returns 200 and /props responds."""
        self.port = allocate_ephemeral_loopback_port()
        self.slot_save_dir = Path(tempfile.mkdtemp(prefix="lmnk_slots_"))
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log_fh = self.log_path.open("wb")

        args = [
            str(self.server_exe),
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
        self.normalized_launch_flags = [
            "--alias",
            self.model_alias,
            "--host",
            "127.0.0.1",
            "--port",
            "<ephemeral>",
            "--ctx-size",
            str(self.ctx_size),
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

        self.proc = subprocess.Popen(
            args,
            stdin=subprocess.DEVNULL,
            stdout=self._log_fh,
            stderr=subprocess.STDOUT,
            shell=False,
        )
        try:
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
        """Terminate llama-server.exe reliably and remove temporary slot-save directory."""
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
    """Managed BOM-free UTF-8 JSON-Lines client for shadow_llama_bench.exe."""

    def __init__(self, driver_exe: Path, default_timeout_sec: float = 90.0) -> None:
        self.driver_exe = driver_exe
        self.default_timeout_sec = default_timeout_sec
        self.proc: subprocess.Popen[bytes] | None = None
        self._stdout_queue: queue.Queue[str | None] = queue.Queue()
        self._reader_thread: threading.Thread | None = None

    def start(self) -> None:
        """Launch shadow_llama_bench.exe with binary pipes for strict BOM-free UTF-8 LF I/O."""
        self.proc = subprocess.Popen(
            [str(self.driver_exe)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            shell=False,
        )
        self._stdout_queue = queue.Queue()
        self._reader_thread = threading.Thread(target=self._read_stdout_loop, daemon=True)
        self._reader_thread.start()

    def _read_stdout_loop(self) -> None:
        assert self.proc is not None and self.proc.stdout is not None
        try:
            while True:
                raw_line = self.proc.stdout.readline()
                if not raw_line:
                    break
                self._stdout_queue.put(raw_line.decode("utf-8", errors="replace").strip())
        finally:
            self._stdout_queue.put(None)

    def send_command(self, payload: dict[str, Any], timeout_sec: float | None = None) -> dict[str, Any]:
        """Send one BOM-free UTF-8 JSON line and parse the single-line JSON response."""
        if self.proc is None or self.proc.stdin is None:
            raise RuntimeError("driver_not_started")
        if self.proc.poll() is not None:
            raise RuntimeError(f"driver_exited_with_code_{self.proc.returncode}")

        line_bytes = (json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n").encode(
            "utf-8"
        )
        assert not line_bytes.startswith(b"\xef\xbb\xbf")
        self.proc.stdin.write(line_bytes)
        self.proc.stdin.flush()

        wait_sec = timeout_sec if timeout_sec is not None else self.default_timeout_sec
        try:
            reply = self._stdout_queue.get(timeout=wait_sec)
        except queue.Empty as exc:
            raise TimeoutError(f"driver_command_timeout_{payload.get('cmd', 'unknown')}") from exc
        if reply is None:
            code = self.proc.poll()
            raise RuntimeError(f"driver_eof_unexpected_code_{code}")
        return json.loads(reply)

    def close(self) -> None:
        """Send quit, wait with bounded deadline, and kill if still alive."""
        if self.proc is None:
            return
        try:
            if self.proc.poll() is None:
                try:
                    self.send_command({"cmd": "quit"}, timeout_sec=5.0)
                except (OSError, RuntimeError, TimeoutError, json.JSONDecodeError):
                    pass
                try:
                    self.proc.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    self.proc.terminate()
                    try:
                        self.proc.wait(timeout=5.0)
                    except subprocess.TimeoutExpired:
                        self.proc.kill()
                        self.proc.wait(timeout=5.0)
        finally:
            for stream in (self.proc.stdin, self.proc.stdout, self.proc.stderr):
                if stream is not None:
                    try:
                        stream.close()
                    except OSError:
                        pass
            self.proc = None

    def __enter__(self) -> ShadowBenchDriver:
        self.start()
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        self.close()
