# name: ffi/bindings/python/liminika_ffi/__init__.py
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Zero-pip, zero-logic, fail-closed Python wrapper over the LiminiKa v0.10.0 C-ABI.

Delegates all state-space, Shadow, and container logic directly to the Rust `liminika_ffi`
shared library while enforcing strict Python-side type/range/buffer hygiene and preserving
4-state `Lacuna` and two-zone (`PublicOnly` / `Confined`) boundaries.
"""

from __future__ import annotations

from collections.abc import Sequence
import ctypes
from ctypes import POINTER, byref, c_size_t, c_uint8
from dataclasses import dataclass
from enum import IntEnum
import os

from . import _abi
from ._abi import (
    LMNK_ABI_VERSION_HEX,
    LMNK_ABI_VERSION_STRING,
    LMNK_CONTAINER_FLAG_COMPILED_CACHE,
    LMNK_CONTAINER_FLAG_LOCAL,
    LMNK_CONTAINER_FLAG_PORTABLE_PACKAGE,
    LMNK_CONTAINER_FLAG_SNAPSHOT,
    LMNK_CONTAINER_PROFILE_CACHE,
    LMNK_CONTAINER_PROFILE_STATE,
    LMNK_CONTAINER_PROFILE_TRACE,
    LMNK_ERR_BUFFER_TOO_SMALL,
    LMNK_ERR_CAPACITY_EXHAUSTED,
    LMNK_ERR_CONTAINER_CORRUPTED,
    LMNK_ERR_LOCAL_CONTAMINATION,
    LMNK_ERR_NOT_FOUND,
    LMNK_ERR_POINTER_OVERLAP,
    LMNK_ERR_POLICY_INVALID,
    LMNK_ERR_STRUCT_SIZE,
    LMNK_ERR_TOPOLOGY_INVALID,
    LMNK_ERR_VERSION_MISMATCH,
    LMNK_OK,
    LMNK_SECTION_BOUND_BANK,
    LMNK_SECTION_CONTENT_HASH,
    LMNK_SECTION_KERNEL_STATE,
    LMNK_SECTION_SIGNATURE,
    LMNK_SECTION_TRACE_BANK,
    LMNK_SHADOW_BRANCH_FLAG_BYPASS_OK,
    LMNK_SHADOW_BRANCH_FLAG_CONFINED,
    LMNK_SHADOW_BRANCH_FLAG_MASKED,
    LMNK_SHADOW_BRANCH_FLAG_VETOED,
    LMNK_SHADOW_MAX_BRANCHES,
    LMNK_SHADOW_NO_SELECTION,
    LMNK_SHADOW_ZONE_CONFINED,
    LMNK_SHADOW_ZONE_PUBLIC_ONLY,
    LmnkBoundaryPulse,
    LmnkContainerSectionView,
    LmnkContainerVerifyReport,
    LmnkContainerWriteParams,
    LmnkPublicEvalParams,
    LmnkSectionInput,
    LmnkShadowSelectParams,
    LmnkShadowVerdict,
    load_raw_library,
    pack_lanes4,
    pulse_state_clearance,
    pulse_state_lacuna,
)

__all__ = [
    "LMNK_ABI_VERSION_HEX",
    "LMNK_ABI_VERSION_STRING",
    "LMNK_CONTAINER_FLAG_COMPILED_CACHE",
    "LMNK_CONTAINER_FLAG_LOCAL",
    "LMNK_CONTAINER_FLAG_PORTABLE_PACKAGE",
    "LMNK_CONTAINER_FLAG_SNAPSHOT",
    "LMNK_CONTAINER_PROFILE_CACHE",
    "LMNK_CONTAINER_PROFILE_STATE",
    "LMNK_CONTAINER_PROFILE_TRACE",
    "LMNK_SECTION_BOUND_BANK",
    "LMNK_SECTION_CONTENT_HASH",
    "LMNK_SECTION_KERNEL_STATE",
    "LMNK_SECTION_SIGNATURE",
    "LMNK_SECTION_TRACE_BANK",
    "LMNK_SHADOW_BRANCH_FLAG_BYPASS_OK",
    "LMNK_SHADOW_BRANCH_FLAG_CONFINED",
    "LMNK_SHADOW_BRANCH_FLAG_MASKED",
    "LMNK_SHADOW_BRANCH_FLAG_VETOED",
    "BoundaryPulseView",
    "ContainerCodec",
    "ContainerVerifyReport",
    "Lacuna",
    "LmnkBoundaryError",
    "LmnkBufferTooSmallError",
    "LmnkCapacityError",
    "LmnkConfinementError",
    "LmnkContainerError",
    "LmnkDomainError",
    "LmnkError",
    "LmnkNotFoundError",
    "LmnkOverlapError",
    "LmnkPolicyError",
    "LmnkStructSizeError",
    "LmnkTopologyError",
    "LmnkUndefinedFaultError",
    "SectionView",
    "ShadowArbiter",
    "ShadowBranch",
    "ShadowStatus",
    "ShadowVerdict",
    "eval_public_default",
    "load_raw_library",
]


class Lacuna(IntEnum):
    """Canonical four-state boundary classification (never collapsed to bool/None)."""

    UNOBSERVED = _abi.LMNK_LACUNA_UNOBSERVED
    INTERIOR = _abi.LMNK_LACUNA_INTERIOR
    EXTERIOR = _abi.LMNK_LACUNA_EXTERIOR
    UNDEFINED = _abi.LMNK_LACUNA_UNDEFINED


class ShadowStatus(IntEnum):
    """Canonical four-state Shadow evaluation outcome status."""

    SKIP = _abi.LMNK_SHADOW_STATUS_SKIP
    NOMINAL = _abi.LMNK_SHADOW_STATUS_NOMINAL
    EVALUATED = _abi.LMNK_SHADOW_STATUS_EVALUATED
    UNDEFINED = _abi.LMNK_SHADOW_STATUS_UNDEFINED


class LmnkError(Exception):
    """Base exception for all non-LMNK_OK C-ABI returns."""

    def __init__(self, status_code: int, status_name: str, context: str = "") -> None:
        self.status_code = status_code
        self.status_name = status_name
        detail = f"{status_name} ({status_code})"
        if context:
            detail = f"{context}: {detail}"
        super().__init__(detail)


class LmnkBoundaryError(LmnkError):
    """Band 1 (-1..-9): call-boundary argument, pointer, alignment, size, or overlap error."""


class LmnkStructSizeError(LmnkBoundaryError):
    """LMNK_ERR_STRUCT_SIZE (-4): Prefix-Compat struct_size out of bounds."""


class LmnkBufferTooSmallError(LmnkBoundaryError):
    """LMNK_ERR_BUFFER_TOO_SMALL (-5): output buffer smaller than required."""


class LmnkOverlapError(LmnkBoundaryError):
    """LMNK_ERR_POINTER_OVERLAP (-7): overlapping input/output pointer ranges."""


class LmnkDomainError(LmnkError):
    """Band 2 (-10..-19): domain state, topology, capacity, lookup, or policy error."""


class LmnkTopologyError(LmnkDomainError):
    """LMNK_ERR_TOPOLOGY_INVALID (-11): invalid space topology layout or masks."""


class LmnkCapacityError(LmnkDomainError):
    """LMNK_ERR_CAPACITY_EXHAUSTED (-12): fixed-capacity state bank exhausted."""


class LmnkNotFoundError(LmnkDomainError):
    """LMNK_ERR_NOT_FOUND (-13): requested section or entry not present."""


class LmnkPolicyError(LmnkDomainError):
    """LMNK_ERR_POLICY_INVALID (-14): invalid policy clause, range, or flag combination."""


class LmnkContainerError(LmnkError):
    """Band 3 (-20..-29): container version mismatch or CRC/structural corruption."""


class LmnkConfinementError(LmnkError):
    """Band 4 (-30..-39): zone confinement or LOCAL/PORTABLE isolation violation."""


class LmnkUndefinedFaultError(LmnkDomainError):
    """Semantic fail-closed fault raised when a Shadow verdict yields Lacuna.UNDEFINED."""

    def __init__(self, verdict: ShadowVerdict) -> None:
        self.verdict = verdict
        super().__init__(
            LMNK_OK,
            "LMNK_LACUNA_UNDEFINED",
            f"shadow verdict resolved to Lacuna.UNDEFINED "
            f"(why_rejected_mask=0x{verdict.why_rejected_mask:02X})",
        )


def _raise_for_status(lib: ctypes.CDLL, status: int, context: str) -> None:
    if status == LMNK_OK:
        return
    raw_name = lib.lmnk_status_to_string(status)
    name = (
        raw_name.decode("ascii")
        if raw_name
        else _abi.STATUS_NAMES.get(status, "LMNK_ERR_UNKNOWN")
    )
    if status == LMNK_ERR_LOCAL_CONTAMINATION or -39 <= status <= -30:
        raise LmnkConfinementError(status, name, context)
    if status in (LMNK_ERR_VERSION_MISMATCH, LMNK_ERR_CONTAINER_CORRUPTED) or -29 <= status <= -20:
        raise LmnkContainerError(status, name, context)
    if status == LMNK_ERR_POLICY_INVALID:
        raise LmnkPolicyError(status, name, context)
    if status == LMNK_ERR_TOPOLOGY_INVALID:
        raise LmnkTopologyError(status, name, context)
    if status == LMNK_ERR_CAPACITY_EXHAUSTED:
        raise LmnkCapacityError(status, name, context)
    if status == LMNK_ERR_NOT_FOUND:
        raise LmnkNotFoundError(status, name, context)
    if -19 <= status <= -10:
        raise LmnkDomainError(status, name, context)
    if status == LMNK_ERR_POINTER_OVERLAP:
        raise LmnkOverlapError(status, name, context)
    if status == LMNK_ERR_STRUCT_SIZE:
        raise LmnkStructSizeError(status, name, context)
    if status == LMNK_ERR_BUFFER_TOO_SMALL:
        raise LmnkBufferTooSmallError(status, name, context)
    if -9 <= status <= -1:
        raise LmnkBoundaryError(status, name, context)
    raise LmnkError(status, name, context)


def _require_uint(value: object, name: str, max_value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int (bool is rejected), got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{name} must be non-negative, got {value}")
    if value > max_value:
        raise OverflowError(f"{name} exceeds maximum {max_value}: got {value}")
    return int(value)


def _require_bool_flag(value: object, name: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a bool, got {type(value).__name__}")
    return value


def _pin_byte_buffer(data: object, name: str) -> tuple[ctypes.Array[c_uint8], int]:
    """Validates a 1-D C-contiguous unsigned-byte buffer and returns a pinned ctypes array."""
    owned_view = False
    if isinstance(data, memoryview):
        mv = data
        try:
            nbytes = mv.nbytes
        except ValueError as exc:
            raise ValueError(f"{name} is a released memoryview") from exc
    elif isinstance(data, (bytes, bytearray)):
        mv = memoryview(data)
        owned_view = True
        nbytes = mv.nbytes
    else:
        if isinstance(data, (str, int, float, bool)) or data is None:
            raise TypeError(
                f"{name} must be bytes, bytearray, memoryview, or byte buffer; "
                f"got {type(data).__name__}"
            )
        try:
            mv = memoryview(data)  # type: ignore[arg-type]
        except TypeError as exc:
            raise TypeError(
                f"{name} does not expose a readable byte buffer: {type(data).__name__}"
            ) from exc
        owned_view = True
        nbytes = mv.nbytes

    try:
        if mv.ndim != 1 or mv.itemsize != 1 or mv.format != "B":
            raise ValueError(
                f"{name} must be a 1-D unsigned byte buffer (format='B', ndim=1, itemsize=1); "
                f"got format={mv.format!r}, ndim={mv.ndim}, itemsize={mv.itemsize}"
            )
        if not mv.c_contiguous:
            raise BufferError(
                f"{name} must be C-contiguous (non-contiguous strides are rejected)"
            )

        if nbytes == 0:
            arr = (c_uint8 * 1)(0)
            return arr, 0

        arr = (c_uint8 * nbytes).from_buffer_copy(mv)
        return arr, nbytes
    finally:
        if owned_view:
            mv.release()


@dataclass(frozen=True, slots=True)
class ShadowBranch:
    """Immutable descriptor for one branch slot in a width-4 Shadow arbitration call."""

    lacuna: Lacuna | int
    cost: int = 0
    branch_tag: int = 0
    flags: int = 0

    def __post_init__(self) -> None:
        lac_int = _require_uint(self.lacuna, "lacuna", 0xFF)
        if lac_int <= 3:
            object.__setattr__(self, "lacuna", Lacuna(lac_int))
        else:
            object.__setattr__(self, "lacuna", lac_int)
        object.__setattr__(self, "cost", _require_uint(self.cost, "cost", 0xFFFFFFFF))
        object.__setattr__(
            self, "branch_tag", _require_uint(self.branch_tag, "branch_tag", 0xFFFFFFFF)
        )
        object.__setattr__(self, "flags", _require_uint(self.flags, "flags", 0xFF))


@dataclass(frozen=True, slots=True)
class ShadowVerdict:
    """Immutable verdict returned by `lmnk_shadow_select_best`."""

    status: ShadowStatus
    outcome_lacuna: Lacuna
    selected_slot: int | None
    why_rejected_mask: int
    selected_cost: int
    selected_branch_tag: int


@dataclass(frozen=True, slots=True)
class ContainerVerifyReport:
    """Immutable report returned by `lmnk_container_verify`."""

    signature: int
    version: int
    topology_crc32: int
    container_flags: int
    profile_kind: int
    format_minor: int
    total_size: int
    timestamp_epoch_sec: int
    header_crc32: int
    section_table_crc32: int
    section_count: int
    header_reserved: int
    is_local: bool
    is_portable: bool


@dataclass(frozen=True, slots=True)
class SectionView:
    """Immutable section descriptor and verified payload slice from `lmnk_container_find_section`."""

    kind: int
    flags: int
    offset: int
    payload_len: int
    payload: bytes


@dataclass(frozen=True, slots=True)
class BoundaryPulseView:
    """Immutable decoded snapshot of a 64-byte `lmnk_boundary_pulse_t`."""

    epoch_id: int
    locality_sig: int
    lacuna: Lacuna
    clearance: int
    pulse_flags: int
    trigger_code: int
    source_port_mask: int
    selected_port_mask: int
    dropped_port_mask: int
    egress_blocked_mask: int
    pressure_q15: int
    headroom_q7: int
    deficit_q7: int
    conflict_q7: int
    confidence_q7: int


class ShadowArbiter:
    """Thread-safe, zero-logic wrapper for strict width-4 zone-typed Shadow arbitration."""

    def __init__(self, lib_path: str | os.PathLike[str] | None = None) -> None:
        self._lib = load_raw_library(lib_path)

    def _select(
        self,
        zone_mode: int,
        branches: Sequence[ShadowBranch | None],
        *,
        active_mask: int | None,
        required_mask: int,
        raise_on_undefined: bool,
    ) -> ShadowVerdict:
        if not isinstance(branches, Sequence) or isinstance(branches, (str, bytes, bytearray)):
            raise TypeError(f"branches must be a sequence, got {type(branches).__name__}")
        if len(branches) > LMNK_SHADOW_MAX_BRANCHES:
            raise ValueError(
                f"branches length exceeds width-4 limit ({LMNK_SHADOW_MAX_BRANCHES}): "
                f"got {len(branches)}"
            )
        req_mask = _require_uint(required_mask, "required_mask", 0xFF)
        raise_undef = _require_bool_flag(raise_on_undefined, "raise_on_undefined")

        params = LmnkShadowSelectParams.init()
        params.zone_mode = zone_mode
        derived_mask = 0
        for idx, item in enumerate(branches):
            if item is None:
                continue
            if not isinstance(item, ShadowBranch):
                raise TypeError(
                    f"branches[{idx}] must be ShadowBranch or None, got {type(item).__name__}"
                )
            derived_mask |= 1 << idx
            slot = params.branches[idx]
            slot.lacuna = int(item.lacuna)
            slot.flags = int(item.flags)
            slot.reserved = 0
            slot.cost = int(item.cost)
            slot.branch_tag = int(item.branch_tag)
            slot.reserved_tail = 0

        if active_mask is None:
            params.active_mask = derived_mask
        else:
            params.active_mask = _require_uint(active_mask, "active_mask", 0xFF)
        params.required_mask = req_mask
        params.flags = 0
        params.reserved_tail = 0

        raw_verdict = LmnkShadowVerdict.init()
        status = int(self._lib.lmnk_shadow_select_best(byref(params), byref(raw_verdict)))
        _raise_for_status(self._lib, status, "lmnk_shadow_select_best")

        selected = (
            None
            if raw_verdict.selected_slot == LMNK_SHADOW_NO_SELECTION
            else int(raw_verdict.selected_slot)
        )
        verdict = ShadowVerdict(
            status=ShadowStatus(raw_verdict.status),
            outcome_lacuna=Lacuna(raw_verdict.outcome_lacuna),
            selected_slot=selected,
            why_rejected_mask=int(raw_verdict.why_rejected_mask),
            selected_cost=int(raw_verdict.selected_cost),
            selected_branch_tag=int(raw_verdict.selected_branch_tag),
        )
        if raise_undef and verdict.outcome_lacuna == Lacuna.UNDEFINED:
            raise LmnkUndefinedFaultError(verdict)
        return verdict

    def select_public(
        self,
        branches: Sequence[ShadowBranch | None],
        *,
        active_mask: int | None = None,
        required_mask: int = 0,
        raise_on_undefined: bool = True,
    ) -> ShadowVerdict:
        """Evaluates up to 4 branches in `PublicOnly` zone (passes flags verbatim to FFI)."""
        return self._select(
            LMNK_SHADOW_ZONE_PUBLIC_ONLY,
            branches,
            active_mask=active_mask,
            required_mask=required_mask,
            raise_on_undefined=raise_on_undefined,
        )

    def select_confined(
        self,
        branches: Sequence[ShadowBranch | None],
        *,
        active_mask: int | None = None,
        required_mask: int = 0,
        raise_on_undefined: bool = True,
    ) -> ShadowVerdict:
        """Evaluates up to 4 branches in `Confined` zone (permits `CONFINED` branches)."""
        return self._select(
            LMNK_SHADOW_ZONE_CONFINED,
            branches,
            active_mask=active_mask,
            required_mask=required_mask,
            raise_on_undefined=raise_on_undefined,
        )


class ContainerCodec:
    """Thread-safe, zero-logic wrapper for 64B-aligned `LMNK` binary container I/O."""

    def __init__(self, lib_path: str | os.PathLike[str] | None = None) -> None:
        self._lib = load_raw_library(lib_path)

    def write(
        self,
        profile_kind: int,
        flags: int,
        sections: Sequence[tuple[int, object] | tuple[int, object, int]],
        *,
        topology_crc32: int = 0,
        format_minor: int = 0,
        timestamp_epoch_sec: int = 0,
    ) -> bytes:
        """Encodes typed payload sections into a verified 64B-aligned `LMNK` container."""
        if not isinstance(sections, Sequence) or isinstance(sections, (str, bytes, bytearray)):
            raise TypeError(f"sections must be a sequence, got {type(sections).__name__}")

        wp = LmnkContainerWriteParams.init()
        wp.container_flags = _require_uint(flags, "flags", 0xFFFFFFFF)
        wp.topology_crc32 = _require_uint(topology_crc32, "topology_crc32", 0xFFFFFFFF)
        wp.profile_kind = _require_uint(profile_kind, "profile_kind", 0xFFFF)
        wp.format_minor = _require_uint(format_minor, "format_minor", 0xFFFF)
        wp.timestamp_epoch_sec = _require_uint(
            timestamp_epoch_sec, "timestamp_epoch_sec", 0xFFFFFFFFFFFFFFFF
        )
        wp.reserved_tail = 0

        count = len(sections)
        pinned_arrays: list[ctypes.Array[c_uint8]] = []
        sec_array = (LmnkSectionInput * count)() if count > 0 else None

        try:
            for idx, entry in enumerate(sections):
                if not isinstance(entry, tuple) or len(entry) not in (2, 3):
                    raise TypeError(
                        f"sections[{idx}] must be (kind, payload) or (kind, payload, flags)"
                    )
                kind = _require_uint(entry[0], f"sections[{idx}].kind", 0xFFFF)
                sec_flags = (
                    _require_uint(entry[2], f"sections[{idx}].flags", 0xFFFF)
                    if len(entry) == 3
                    else 0
                )
                arr, nbytes = _pin_byte_buffer(entry[1], f"sections[{idx}].payload")
                pinned_arrays.append(arr)
                assert sec_array is not None
                sec_array[idx].payload = ctypes.cast(arr, POINTER(c_uint8))
                sec_array[idx].payload_len = nbytes
                sec_array[idx].kind = kind
                sec_array[idx].flags = sec_flags
                sec_array[idx].reserved = 0

            sec_ptr = sec_array if sec_array is not None else None
            required = c_size_t(0)
            st_query = int(
                self._lib.lmnk_container_write(
                    byref(wp), sec_ptr, count, None, 0, byref(required)
                )
            )
            _raise_for_status(self._lib, st_query, "lmnk_container_write(size_query)")

            req_len = int(required.value)
            out_buf = (c_uint8 * req_len)()
            written = c_size_t(0)
            st_write = int(
                self._lib.lmnk_container_write(
                    byref(wp),
                    sec_ptr,
                    count,
                    ctypes.cast(out_buf, POINTER(c_uint8)),
                    req_len,
                    byref(written),
                )
            )
            _raise_for_status(self._lib, st_write, "lmnk_container_write")
            return bytes(memoryview(out_buf)[: int(written.value)])
        finally:
            pinned_arrays.clear()

    def verify(self, data: object) -> ContainerVerifyReport:
        """Exhaustively verifies a `LMNK` container buffer and returns its metadata report."""
        arr, nbytes = _pin_byte_buffer(data, "data")
        report = LmnkContainerVerifyReport.init()
        status = int(
            self._lib.lmnk_container_verify(
                ctypes.cast(arr, POINTER(c_uint8)), nbytes, byref(report)
            )
        )
        _raise_for_status(self._lib, status, "lmnk_container_verify")
        return ContainerVerifyReport(
            signature=int(report.signature),
            version=int(report.version),
            topology_crc32=int(report.topology_crc32),
            container_flags=int(report.container_flags),
            profile_kind=int(report.profile_kind),
            format_minor=int(report.format_minor),
            total_size=int(report.total_size),
            timestamp_epoch_sec=int(report.timestamp_epoch_sec),
            header_crc32=int(report.header_crc32),
            section_table_crc32=int(report.section_table_crc32),
            section_count=int(report.section_count),
            header_reserved=int(report.header_reserved),
            is_local=bool(report.is_local),
            is_portable=bool(report.is_portable),
        )

    def find_section(self, data: object, kind: int) -> SectionView:
        """Verifies `data` and returns the aligned section view and copied payload slice."""
        kind_u16 = _require_uint(kind, "kind", 0xFFFF)
        arr, nbytes = _pin_byte_buffer(data, "data")
        raw_view = LmnkContainerSectionView.init()
        status = int(
            self._lib.lmnk_container_find_section(
                ctypes.cast(arr, POINTER(c_uint8)), nbytes, kind_u16, byref(raw_view)
            )
        )
        _raise_for_status(self._lib, status, "lmnk_container_find_section")

        offset = int(raw_view.offset)
        payload_len = int(raw_view.payload_len)
        if (offset % 64) != 0 or payload_len == 0 or offset + payload_len > nbytes:
            raise LmnkContainerError(
                LMNK_ERR_CONTAINER_CORRUPTED,
                "LMNK_ERR_CONTAINER_CORRUPTED",
                "section view bounds postcondition failed",
            )
        return SectionView(
            kind=int(raw_view.kind),
            flags=int(raw_view.flags),
            offset=offset,
            payload_len=payload_len,
            payload=bytes(memoryview(arr)[offset : offset + payload_len]),
        )


def eval_public_default(
    lanes: Sequence[Lacuna | int],
    *,
    active_mask: int | None = None,
    locality_sig: int = 0,
    pressure_q15: int = 0,
    load_sample_q15: int = 0,
    policy_tag: int = 0,
    restrict_mask: int = 0,
    conflict_q7: int = 0,
    deficit_q7: int = 0,
    confidence_q7: int = 100,
    external_fault: int = 0,
    lib_path: str | os.PathLike[str] | None = None,
) -> BoundaryPulseView:
    """Evaluates up to 4 public Lacuna lanes against the built-in 4-port public topology."""
    if not isinstance(lanes, Sequence) or isinstance(lanes, (str, bytes, bytearray)):
        raise TypeError(f"lanes must be a sequence, got {type(lanes).__name__}")
    if len(lanes) > 4:
        raise ValueError(f"lanes length exceeds 4: got {len(lanes)}")

    vals = [0, 0, 0, 0]
    derived_mask = 0
    for idx, lane in enumerate(lanes):
        code = _require_uint(lane, f"lanes[{idx}]", 0x03)
        vals[idx] = code
        derived_mask |= 1 << idx

    params = LmnkPublicEvalParams.init()
    params.locality_sig = _require_uint(locality_sig, "locality_sig", 0xFFFFFFFF)
    params.pressure_q15 = _require_uint(pressure_q15, "pressure_q15", 0xFFFF)
    params.load_sample_q15 = _require_uint(load_sample_q15, "load_sample_q15", 0xFFFF)
    params.raw_lanes4 = pack_lanes4(vals[0], vals[1], vals[2], vals[3])
    params.policy_tag = _require_uint(policy_tag, "policy_tag", 0xFF)
    params.restrict_mask = _require_uint(restrict_mask, "restrict_mask", 0xFF)
    params.conflict_q7 = _require_uint(conflict_q7, "conflict_q7", 0xFF)
    params.deficit_q7 = _require_uint(deficit_q7, "deficit_q7", 0xFF)
    params.confidence_q7 = _require_uint(confidence_q7, "confidence_q7", 0xFF)
    params.external_fault = _require_uint(external_fault, "external_fault", 0xFF)
    params.active_mask = (
        derived_mask if active_mask is None else _require_uint(active_mask, "active_mask", 0xFF)
    )
    params.reserved_tail = 0

    lib = load_raw_library(lib_path)
    pulse = LmnkBoundaryPulse()
    status = int(lib.lmnk_eval_public_default(byref(params), byref(pulse)))
    _raise_for_status(lib, status, "lmnk_eval_public_default")
    return BoundaryPulseView(
        epoch_id=int(pulse.epoch_id),
        locality_sig=int(pulse.locality_sig),
        lacuna=Lacuna(pulse_state_lacuna(int(pulse.state_code))),
        clearance=int(pulse_state_clearance(int(pulse.state_code))),
        pulse_flags=int(pulse.pulse_flags),
        trigger_code=int(pulse.trigger_code),
        source_port_mask=int(pulse.source_port_mask),
        selected_port_mask=int(pulse.selected_port_mask),
        dropped_port_mask=int(pulse.dropped_port_mask),
        egress_blocked_mask=int(pulse.egress_blocked_mask),
        pressure_q15=int(pulse.pressure_q15),
        headroom_q7=int(pulse.headroom_q7),
        deficit_q7=int(pulse.deficit_q7),
        conflict_q7=int(pulse.conflict_q7),
        confidence_q7=int(pulse.confidence_q7),
    )
