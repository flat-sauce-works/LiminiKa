# name: tools/bench/env_probe.py
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Non-WMI host environment probe, Positive-Only license check, and PII-zero provenance."""

from __future__ import annotations

import ctypes
import datetime
import hashlib
import locale
import os
import platform
import re
import subprocess
import sys
import unicodedata
from pathlib import Path
from typing import Any, Sequence

# Positive-Only permissive license allowlist (never list disallowed licenses).
ALLOWED_PERMISSIVE_LICENSES: frozenset[str] = frozenset(
    {
        "mit",
        "apache-2.0",
        "bsd-2-clause",
        "bsd-3-clause",
        "isc",
        "unlicense",
        "0bsd",
        "cc0-1.0",
    }
)

_WIN_ABS_PATH_RE = re.compile(r"(?<![A-Za-z0-9_])[A-Za-z]:[\\/]|[A-Za-z]:\\")
_WIN_DRIVE_REL_RE = re.compile(r"(?<![A-Za-z0-9_])[A-Za-z]:[^\s:/\\]")
_WIN_NAMESPACE_RE = re.compile(r"(?:\\{2,}|//)[?.](?:\\+|/)")
_UNC_PATH_RE = re.compile(
    r"(?:\\{2,}[A-Za-z0-9_.\-\[:]+[\\/]|(?<!:)//[A-Za-z0-9_.\-\[:]+[\\/])"
)
_WIN_ROOT_REL_RE = re.compile(
    r"\\+(?:Users|Windows|Program Files|ProgramData)\\+", re.IGNORECASE
)
_UNIX_HOME_RE = re.compile(
    r"(?:/home/|/Users/|/root/|(?:^|[\s\"'(=])/(?:home|users|root)(?:/|$|[\s\"')]))",
    re.IGNORECASE,
)
_TILDE_HOME_RE = re.compile(r"(?<![A-Za-z0-9_])~[A-Za-z0-9._-]{0,32}/")
_FILE_URI_RE = re.compile(r"file://", re.IGNORECASE)
_URI_SCHEME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*://")
_UUID_RE = re.compile(
    r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"
)
_IPV4_RE = re.compile(r"\b(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})\b")
_IPV4_VERSION_EXEMPT_KEYS: frozenset[str] = frozenset(
    {
        "os_display",
        "os_version",
        "driver_version",
        "python_version",
        "version_output_live",
        "build_info",
    }
)
_WINDOWS_FORBIDDEN_LEAF_CHARS: frozenset[str] = frozenset(':<>"|?*\\/')
_WINDOWS_RESERVED_EXACT: frozenset[str] = frozenset(
    {"con", "prn", "aux", "nul", "clock$", "conin$", "conout$"}
)
_WINDOWS_RESERVED_DIGITS: frozenset[str] = frozenset(
    {"0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "\u00b9", "\u00b2", "\u00b3"}
)


def has_disallowed_control_or_bidi(text: str) -> bool:
    """Return True if text contains NUL, ASCII/Unicode control, BiDi, or invisible BOM chars."""
    for ch in text:
        cp = ord(ch)
        if cp < 0x20 or cp == 0x7F or (0x80 <= cp <= 0x9F):
            return True
        if (
            (0x202A <= cp <= 0x202E)
            or (0x2066 <= cp <= 0x2069)
            or (0x200B <= cp <= 0x200F)
            or cp in (0x061C, 0xFEFF)
        ):
            return True
        if unicodedata.category(ch) == "Cc":
            return True
    return False


def _is_windows_reserved_device_name(segment: str) -> bool:
    raw_stem = segment.split(".", 1)[0].rstrip(" ")
    if not raw_stem:
        return False
    low = raw_stem.lower()
    if low in _WINDOWS_RESERVED_EXACT:
        return True
    if len(low) == 4 and low[:3] in ("com", "lpt") and low[3] in _WINDOWS_RESERVED_DIGITS:
        return True
    return False


def find_host_path_violation(text: str) -> str | None:
    """Detect host filesystem path, UNC, verbatim, drive-relative, or file:// fragments OS-agnostically."""
    if _WIN_NAMESPACE_RE.search(text):
        return "contains Windows verbatim or device namespace path"
    if _WIN_ABS_PATH_RE.search(text):
        return "contains Windows absolute drive path"
    if _UNC_PATH_RE.search(text):
        return "contains UNC network path"
    if _WIN_ROOT_REL_RE.search(text):
        return "contains Windows root-relative host path"
    if _UNIX_HOME_RE.search(text):
        return "contains Unix user home path"
    if _TILDE_HOME_RE.search(text):
        return "contains tilde user home path"
    if _FILE_URI_RE.search(text):
        return "contains file:// URI"
    if _WIN_DRIVE_REL_RE.search(text):
        return "contains Windows drive-relative path"
    return None


def _is_safe_leaf_segment(segment: str) -> bool:
    if not segment or segment in (".", ".."):
        return False
    if has_disallowed_control_or_bidi(segment):
        return False
    if any(ch in _WINDOWS_FORBIDDEN_LEAF_CHARS for ch in segment):
        return False
    if segment.endswith(".") or segment.endswith(" "):
        return False
    if _is_windows_reserved_device_name(segment):
        return False
    if find_host_path_violation(segment) is not None:
        return False
    return True


def _extract_unc_leaf(rest: str) -> str | None:
    if not rest or rest[0] in ("\\", "/"):
        return None
    raw_parts = re.split(r"[\\/]", rest)
    if len(raw_parts) < 3:
        return None
    if not raw_parts[0] or not raw_parts[1]:
        return None
    tail = [p for p in raw_parts[2:] if p]
    if not tail:
        return None
    if any(p == ".." for p in raw_parts):
        return None
    leaf = tail[-1]
    return leaf if _is_safe_leaf_segment(leaf) else None


def extract_safe_basename(raw_path: str) -> str | None:
    """Pure, OS-independent file basename extractor (zero pathlib.Path or os.path usage).

    Handles Windows absolute/verbatim/drive-relative/UNC, POSIX absolute/relative, and mixed
    separators identically on Windows, Linux, and macOS. Returns None fail-closed for directories
    (trailing separators or bare home roots), UNC roots without file parts, bare drives, roots,
    URI schemes, traversal (`.`/`..`), blank strings, reserved device names, or control/BiDi chars.
    """
    if not isinstance(raw_path, str):
        return None
    if not raw_path or not raw_path.strip():
        return None
    if has_disallowed_control_or_bidi(raw_path):
        return None
    if raw_path.endswith("/") or raw_path.endswith("\\"):
        return None
    if _URI_SCHEME_RE.match(raw_path):
        return None
    if raw_path.startswith("\\/") or raw_path.startswith("/\\"):
        return None

    # 1. Win32 device namespace (`\\.\...`, `//./...`) always fails closed.
    if raw_path.startswith("\\\\.\\") or raw_path.startswith("//./"):
        return None

    # 2. Windows verbatim prefix (`\\?\...` or `//?/...`).
    if raw_path.startswith("\\\\?\\") or raw_path.startswith("//?/"):
        is_backslash_verbatim = raw_path.startswith("\\\\?\\")
        rem = raw_path[4:]
        if len(rem) >= 4 and rem[:3].lower() == "unc" and rem[3] in ("\\", "/"):
            return _extract_unc_leaf(rem[4:])
        if (
            len(rem) >= 4
            and rem[0].isascii()
            and rem[0].isalpha()
            and rem[1] == ":"
            and rem[2] == ("\\" if is_backslash_verbatim else "/")
        ):
            segs = [p for p in re.split(r"[\\/]", rem[3:]) if p]
            if not segs or any(p == ".." for p in segs):
                return None
            if len(segs) == 2 and segs[0].lower() == "users":
                return None
            leaf = segs[-1]
            return leaf if _is_safe_leaf_segment(leaf) else None
        return None

    # 3. UNC paths (`\\server\share\file` or `//server/share/file`).
    if raw_path.startswith("\\\\") or raw_path.startswith("//"):
        return _extract_unc_leaf(raw_path[2:])

    # 4. Windows drive absolute (`C:\...`, `C:/...`, `C:\\...`) and drive-relative (`C:file`).
    if len(raw_path) >= 2 and raw_path[0].isascii() and raw_path[0].isalpha() and raw_path[1] == ":":
        after_drive = raw_path[2:]
        if not after_drive:
            return None
        body = after_drive.lstrip("\\/")
        if not body:
            return None
        segs = [p for p in re.split(r"[\\/]", body) if p]
        if not segs or any(p == ".." for p in segs):
            return None
        if len(segs) == 2 and segs[0].lower() == "users":
            return None
        leaf = segs[-1]
        return leaf if _is_safe_leaf_segment(leaf) else None

    # 5. POSIX absolute or cross-OS relative path.
    is_posix_abs = raw_path.startswith("/")
    segs = [p for p in re.split(r"[\\/]", raw_path) if p]
    if not segs or any(p == ".." for p in segs):
        return None
    if is_posix_abs:
        if len(segs) == 1 and segs[0].lower() == "root":
            return None
        if len(segs) == 2 and segs[0].lower() in ("home", "users"):
            return None
    elif len(segs) == 1 and segs[0].startswith("~"):
        return None
    leaf = segs[-1]
    return leaf if _is_safe_leaf_segment(leaf) else None


def validate_safe_relative_pack_path(rel_path: str) -> tuple[str, ...]:
    """Validate a POSIX-relative pack locator OS-agnostically and return its safe segments."""
    if not isinstance(rel_path, str) or not rel_path:
        raise ValueError("pack path must be a non-empty string")
    if has_disallowed_control_or_bidi(rel_path):
        raise ValueError("pack path contains disallowed control or BiDi character")
    if "\\" in rel_path:
        raise ValueError(f"pack path must use forward slashes only: {rel_path}")
    if rel_path.startswith("/") or rel_path.endswith("/"):
        raise ValueError(f"pack path must be relative without leading/trailing slash: {rel_path}")
    if len(rel_path) >= 2 and rel_path[0].isascii() and rel_path[0].isalpha() and rel_path[1] == ":":
        raise ValueError(f"pack path must not contain a drive prefix: {rel_path}")
    segs = tuple(rel_path.split("/"))
    for seg in segs:
        if not _is_safe_leaf_segment(seg):
            raise ValueError(f"pack path contains unsafe segment: {rel_path}")
    return segs


def is_permissive_license(raw_license: str) -> bool:
    """Return True strictly when raw_license matches the Positive-Only permissive allowlist."""
    cleaned = raw_license.strip().lower()
    if not cleaned:
        return False
    parts = [p.strip() for p in re.split(r"\bor\b|\band\b", cleaned) if p.strip()]
    if not parts:
        return False
    return all(part in ALLOWED_PERMISSIVE_LICENSES for part in parts)


def sha256_file(path: Path) -> str:
    """Compute lowercase SHA-256 hex digest of a file in bounded streaming chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def sha256_bytes(data: bytes) -> str:
    """Compute lowercase SHA-256 hex digest of bytes."""
    return hashlib.sha256(data).hexdigest()


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def utc_run_id(prefix: str = "dev") -> str:
    """Return a filesystem-safe UTC run identifier."""
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{prefix}_{stamp}"


def probe_os_profile() -> dict[str, Any]:
    """Capture Positive-Only OS technical metadata without hostnames or usernames."""
    system = platform.system()
    machine = platform.machine()
    info: dict[str, Any] = {
        "system": system,
        "machine": machine,
        "python_version": platform.python_version(),
    }
    if system == "Windows" and hasattr(sys, "getwindowsversion"):
        ver = sys.getwindowsversion()
        display = "Windows 11" if ver.major == 10 and ver.build >= 22000 else f"Windows {ver.major}"
        info["os_display"] = display
        info["os_version"] = f"{ver.major}.{ver.minor}.{ver.build}"
    else:
        rel = platform.release()
        short_rel = re.sub(r"^(\d+\.\d+\.\d+)\.\d+", r"\1", rel)
        info["os_display"] = f"{system} {short_rel}".strip()
        info["os_version"] = rel
    return info


def probe_cpu_profile() -> dict[str, Any]:
    """Capture CPU model name and logical count without WMI."""
    logical_cpus = os.cpu_count() or 0
    model_name = ""
    system = platform.system()
    if system == "Windows":
        try:
            import winreg  # pylint: disable=import-outside-toplevel

            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            ) as key:
                val, _ = winreg.QueryValueEx(key, "ProcessorNameString")
                model_name = str(val).strip()
        except OSError:
            model_name = ""
    elif system == "Darwin":
        try:
            proc = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=5,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                model_name = proc.stdout.strip()
        except (OSError, subprocess.SubprocessError):
            model_name = ""
    elif Path("/proc/cpuinfo").is_file():
        try:
            for line in Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.lower().startswith("model name") and ":" in line:
                    model_name = line.split(":", 1)[1].strip()
                    break
        except OSError:
            model_name = ""
    if not model_name:
        model_name = platform.processor().strip() or "unknown"
    return {"model": model_name, "logical_threads": logical_cpus}


def probe_ram_mib() -> dict[str, int | None]:
    """Capture system RAM totals in MiB without WMI."""
    system = platform.system()
    if system == "Windows":
        try:
            class MemoryStatusEx(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = MemoryStatusEx()
            stat.dwLength = ctypes.sizeof(MemoryStatusEx)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                total_mib = int(stat.ullTotalPhys // (1024 * 1024))
                avail_mib = int(stat.ullAvailPhys // (1024 * 1024))
                used_mib = max(0, total_mib - avail_mib)
                return {
                    "ram_total_mib": total_mib,
                    "ram_used_mib": used_mib,
                    "ram_avail_mib": avail_mib,
                }
        except (OSError, AttributeError):
            pass
    elif system == "Darwin":
        try:
            proc = subprocess.run(
                ["sysctl", "-n", "hw.memsize"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=5,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip().isdigit():
                total_mib = int(proc.stdout.strip()) // (1024 * 1024)
                return {
                    "ram_total_mib": total_mib,
                    "ram_used_mib": None,
                    "ram_avail_mib": None,
                }
        except (OSError, subprocess.SubprocessError, ValueError):
            pass
    elif Path("/proc/meminfo").is_file():
        try:
            total_kb = None
            avail_kb = None
            for line in Path("/proc/meminfo").read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("MemTotal:"):
                    total_kb = int(line.split()[1])
                elif line.startswith("MemAvailable:"):
                    avail_kb = int(line.split()[1])
            if total_kb is not None and avail_kb is not None:
                total_mib = total_kb // 1024
                avail_mib = avail_kb // 1024
                return {
                    "ram_total_mib": total_mib,
                    "ram_used_mib": max(0, total_mib - avail_mib),
                    "ram_avail_mib": avail_mib,
                }
        except (OSError, ValueError):
            pass
    return {"ram_total_mib": None, "ram_used_mib": None, "ram_avail_mib": None}


_UTF8_ENCODING_ALIASES: frozenset[str] = frozenset({"utf-8", "utf8", "utf_8"})


def _normalize_console_encoding_candidates(encodings: Sequence[str]) -> tuple[str, ...]:
    """Deduplicate non-UTF-8 candidate codec names preserving first-seen order."""
    out: list[str] = []
    seen: set[str] = set()
    for raw_enc in encodings:
        enc = str(raw_enc).strip()
        if not enc:
            continue
        low = enc.lower()
        if low in _UTF8_ENCODING_ALIASES or low in seen:
            continue
        seen.add(low)
        out.append(enc)
    return tuple(out)


def _default_console_fallback_encodings() -> tuple[str, ...]:
    """Return host-derived non-UTF-8 console fallback encodings without locale hardcoding."""
    raw: list[str] = []
    if sys.platform == "win32":
        try:
            cp = int(ctypes.windll.kernel32.GetConsoleOutputCP())
            if cp > 0 and cp != 65001:
                raw.append(f"cp{cp}")
        except (OSError, AttributeError, ValueError):
            pass
        raw.extend(("oem", "mbcs"))
    get_enc = getattr(locale, "getencoding", None)
    try:
        host_enc = get_enc() if callable(get_enc) else locale.getpreferredencoding(False)
        if isinstance(host_enc, str) and host_enc.strip():
            raw.append(host_enc)
    except Exception:
        pass
    return _normalize_console_encoding_candidates(raw)


def decode_console_bytes(
    raw: bytes,
    *,
    fallback_encodings: Sequence[str] | None = None,
) -> str:
    """Decode CLI stdout bytes via strict UTF-8, host/injected codepages, then UTF-8 replace."""
    if not raw:
        return ""
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        pass
    candidates = (
        _default_console_fallback_encodings()
        if fallback_encodings is None
        else _normalize_console_encoding_candidates(fallback_encodings)
    )
    for enc in candidates:
        try:
            return raw.decode(enc)
        except (LookupError, UnicodeDecodeError):
            continue
    return raw.decode("utf-8", errors="replace")


def probe_power_plan() -> str:
    """Capture active Windows power plan display name without scheme GUIDs."""
    if platform.system() != "Windows":
        return "not_applicable"
    try:
        proc = subprocess.run(
            ["powercfg", "/getactivescheme"],
            capture_output=True,
            timeout=5,
            check=False,
        )
        if proc.returncode == 0:
            raw_out = proc.stdout if isinstance(proc.stdout, bytes) else str(proc.stdout).encode("utf-8")
            decoded = decode_console_bytes(raw_out).strip()
            match = re.search(r"\(([^()]+)\)\s*$", decoded)
            if match:
                plan = match.group(1).strip()
                if (
                    plan
                    and "\ufffd" not in plan
                    and not has_disallowed_control_or_bidi(plan)
                    and find_host_path_violation(plan) is None
                ):
                    return plan
    except (OSError, subprocess.SubprocessError):
        pass
    return "unknown"


def _parse_optional_int(raw: str) -> int | None:
    cleaned = raw.strip()
    if not cleaned or cleaned.lower() in {"[n/a]", "n/a", "not supported"}:
        return None
    try:
        return int(round(float(cleaned)))
    except ValueError:
        return None


def _parse_optional_float(raw: str) -> float | None:
    cleaned = raw.strip()
    if not cleaned or cleaned.lower() in {"[n/a]", "n/a", "not supported"}:
        return None
    try:
        return round(float(cleaned), 2)
    except ValueError:
        return None


def probe_gpu_snapshot() -> dict[str, Any]:
    """Capture non-WMI GPU snapshot via nvidia-smi (no compute-apps query, zero UUIDs)."""
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,memory.total,memory.used,memory.free,"
                "temperature.gpu,power.draw",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return {"available": False}
        first_line = proc.stdout.strip().splitlines()[0]
        fields = [f.strip() for f in first_line.split(",")]
        if len(fields) < 7:
            return {"available": False}
        return {
            "available": True,
            "name": fields[0],
            "driver_version": fields[1],
            "device_mem_total_mib": _parse_optional_int(fields[2]),
            "device_mem_used_mib": _parse_optional_int(fields[3]),
            "device_mem_free_mib": _parse_optional_int(fields[4]),
            "temp_c": _parse_optional_int(fields[5]),
            "power_draw_w": _parse_optional_float(fields[6]),
        }
    except (OSError, subprocess.SubprocessError):
        return {"available": False}


# Physical safety-margin device-memory thresholds mirrored identically with
# `apps/liminika/kit/src/shadow/control/ablation.rs::derive_device_mem_headroom_q7`.
DEVICE_MEM_NOMINAL_FREE_MIB: int = 2048
DEVICE_MEM_CRITICAL_FREE_MIB: int = 512


def derive_device_mem_headroom_q7(
    device_mem_free_mib: int, device_mem_total_mib: int
) -> int:
    """Project anonymous free/total device memory MiB onto Q0.7 headroom (0..=128)."""
    if device_mem_total_mib <= 0:
        return 0
    nominal_free = max(1, min(DEVICE_MEM_NOMINAL_FREE_MIB, device_mem_total_mib // 2))
    critical_free = min(DEVICE_MEM_CRITICAL_FREE_MIB, nominal_free // 2)
    if device_mem_free_mib >= nominal_free:
        return 128
    if device_mem_free_mib <= critical_free:
        return 0
    span = nominal_free - critical_free
    above = device_mem_free_mib - critical_free
    return max(0, min(128, (above * 128) // span))


def build_host_axis_fields(
    gpu_snap: dict[str, Any],
    ram_snap: dict[str, int | None],
) -> dict[str, Any]:
    """Project live numeric device-memory/RAM/thermal probes into PublicHostAxisSnapshot fields."""
    fields: dict[str, Any] = {}
    avail = bool(gpu_snap.get("available"))
    mem_total = gpu_snap.get("device_mem_total_mib") if avail else None
    mem_used = gpu_snap.get("device_mem_used_mib") if avail else None
    mem_free = gpu_snap.get("device_mem_free_mib") if avail else None
    temp_c = gpu_snap.get("temp_c") if avail else None

    if isinstance(mem_total, int) and mem_total > 0 and isinstance(mem_free, int):
        headroom_q7 = derive_device_mem_headroom_q7(mem_free, mem_total)
        fields["host_headroom_q7"] = headroom_q7
        fields["host_pressured"] = False
        fields["host_ceiling_or_fault"] = False
    if isinstance(mem_used, int) and mem_used >= 0:
        fields["host_device_mem_used_mib"] = mem_used
    if isinstance(mem_total, int) and mem_total > 0:
        fields["host_device_mem_total_mib"] = mem_total
    if isinstance(temp_c, int) and temp_c >= 0:
        fields["host_temp_c"] = temp_c
    if isinstance(ram_snap.get("ram_used_mib"), int):
        fields["host_ram_used_mib"] = ram_snap["ram_used_mib"]
    if isinstance(ram_snap.get("ram_total_mib"), int):
        fields["host_ram_total_mib"] = ram_snap["ram_total_mib"]
    return fields


def probe_git_provenance(repo_root: Path) -> dict[str, Any]:
    """Capture Git HEAD commit SHA, branch name, and clean/dirty status."""
    commit = "unknown"
    branch = "unknown"
    dirty = True
    try:
        head_proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=5,
            check=False,
        )
        if head_proc.returncode == 0:
            commit = head_proc.stdout.strip()
        br_proc = subprocess.run(
            ["git", "branch", "--show-current"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=5,
            check=False,
        )
        if br_proc.returncode == 0:
            branch = br_proc.stdout.strip() or "detached"
        st_proc = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=5,
            check=False,
        )
        if st_proc.returncode == 0:
            dirty = bool(st_proc.stdout.strip())
    except (OSError, subprocess.SubprocessError):
        pass
    return {"git_commit": commit, "git_branch": branch, "git_dirty": dirty}


def probe_host_environment() -> dict[str, Any]:
    """Capture full Positive-Only PII-zero host technical profile."""
    return {
        "os": probe_os_profile(),
        "cpu": probe_cpu_profile(),
        "ram": probe_ram_mib(),
        "power_plan": probe_power_plan(),
        "gpu_idle": probe_gpu_snapshot(),
    }


def probe_engine_version(inference_bin: Path) -> str:
    """Run llama-server --version and return a sanitized single-line version string."""
    try:
        proc = subprocess.run(
            [str(inference_bin), "--version"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
            check=False,
        )
        if proc.returncode != 0:
            return "unknown"
        raw = (proc.stdout or proc.stderr or "").strip()
        lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
        for ln in lines:
            if ln.lower().startswith("version:") and find_host_path_violation(ln) is None:
                return ln
        for ln in lines:
            if find_host_path_violation(ln) is None:
                return ln
        return "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _collect_sensitive_tokens() -> list[str]:
    tokens: list[str] = []
    for env_key in ("USERNAME", "USER", "LOGNAME", "COMPUTERNAME", "USERDOMAIN"):
        val = os.environ.get(env_key, "").strip()
        if len(val) >= 3:
            tokens.append(val)
    node = platform.node().strip()
    if len(node) >= 3:
        tokens.append(node)
    seen: set[str] = set()
    unique: list[str] = []
    for tok in tokens:
        low = tok.lower()
        if low not in seen:
            seen.add(low)
            unique.append(tok)
    return unique


def audit_pii_free(
    payload: Any,
    extra_sensitive_tokens: list[str] | None = None,
    *,
    _path: str = "$",
) -> list[str]:
    """Recursively scan JSON-like data and return any PII or host-leak violations."""
    tokens = _collect_sensitive_tokens()
    if extra_sensitive_tokens:
        for tok in extra_sensitive_tokens:
            if len(tok) >= 3 and tok.lower() not in {t.lower() for t in tokens}:
                tokens.append(tok)
    return _scan_pii_node(payload, tokens, _path)


def _scan_pii_str(
    text: str,
    sensitive_tokens: list[str],
    path: str,
    *,
    key_name: str = "",
) -> list[str]:
    violations: list[str] = []
    host_violation = find_host_path_violation(text)
    if host_violation is not None:
        violations.append(f"{path}: {host_violation}")
    if _UUID_RE.search(text):
        violations.append(f"{path}: contains UUID literal")
    if key_name not in _IPV4_VERSION_EXEMPT_KEYS:
        for match in _IPV4_RE.finditer(text):
            ip_str = match.group(0)
            octets = [int(match.group(i)) for i in range(1, 5)]
            if all(0 <= o <= 255 for o in octets) and ip_str != "127.0.0.1":
                violations.append(f"{path}: contains non-loopback IPv4 address `{ip_str}`")
    for tok in sensitive_tokens:
        if re.search(rf"(?<![A-Za-z0-9]){re.escape(tok)}(?![A-Za-z0-9])", text, re.IGNORECASE):
            violations.append(f"{path}: contains host-specific sensitive token")
    return violations


def _scan_pii_node(
    node: Any,
    sensitive_tokens: list[str],
    path: str,
    *,
    key_name: str = "",
) -> list[str]:
    violations: list[str] = []
    if isinstance(node, dict):
        for key, val in node.items():
            key_str = str(key)
            violations.extend(
                _scan_pii_str(key_str, sensitive_tokens, f"{path}.<key>", key_name="<key>")
            )
            violations.extend(
                _scan_pii_node(val, sensitive_tokens, f"{path}.{key_str}", key_name=key_str)
            )
    elif isinstance(node, (list, tuple)):
        for idx, item in enumerate(node):
            violations.extend(
                _scan_pii_node(item, sensitive_tokens, f"{path}[{idx}]", key_name=key_name)
            )
    elif isinstance(node, (set, frozenset)):
        for idx, item in enumerate(sorted(node, key=str)):
            violations.extend(
                _scan_pii_node(item, sensitive_tokens, f"{path}[{idx}]", key_name=key_name)
            )
    elif isinstance(node, str):
        violations.extend(_scan_pii_str(node, sensitive_tokens, path, key_name=key_name))
    return violations
