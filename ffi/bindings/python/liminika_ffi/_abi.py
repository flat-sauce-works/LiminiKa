# name: ffi/bindings/python/liminika_ffi/_abi.py
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Low-level 1:1 ctypes contract mirror of the LiminiKa v0.11.0 (0x00000B00) C-ABI.

Uses strictly CPython standard library modules (`ctypes`, `os`, `pathlib`, `sys`) with
native `ctypes.Structure` layouts, fixed-width scalar types only (never `c_long` / `c_ulong`),
and explicit `ctypes.CDLL` loading over validated absolute library paths.
"""

from __future__ import annotations

import ctypes
from ctypes import (
    POINTER,
    Structure,
    c_char_p,
    c_int16,
    c_int32,
    c_size_t,
    c_uint8,
    c_uint16,
    c_uint32,
    c_uint64,
    sizeof,
)
import os
from pathlib import Path
import sys

if sys.version_info < (3, 10):
    raise RuntimeError("liminika_ffi requires Python 3.10 or newer")
if sys.byteorder != "little":
    raise RuntimeError(f"LiminiKa C-ABI requires little-endian host, got {sys.byteorder!r}")

# ---------------------------------------------------------------------------
# ABI version, compatibility mask, and capability flags
# ---------------------------------------------------------------------------
LMNK_ABI_VERSION_MAJOR = 0
LMNK_ABI_VERSION_MINOR = 11
LMNK_ABI_VERSION_PATCH = 0
LMNK_ABI_VERSION_HEX = 0x00000B00
LMNK_ABI_COMPAT_MASK = 0xFFFF0000
LMNK_ABI_VERSION_STRING = "0.11.0"
LMNK_MAX_PREFIX_TAIL_SLACK = 256

LMNK_CAP_SWAR_BASELINE = 1 << 0
LMNK_CAP_SIMD_AVX2 = 1 << 1
LMNK_CAP_SIMD_NEON = 1 << 2
LMNK_CAP_SIMD_WASM128 = 1 << 3
LMNK_CAP_ZERO_ALLOC_CORE = 1 << 4
LMNK_CAP_ZERO_FLOAT_KERNEL = 1 << 5
LMNK_CAP_CONTAINER_CRC32 = 1 << 6
LMNK_CAP_LACUNA_TABLE_64B = 1 << 7
LMNK_CAP_SHADOW_SELECT = 1 << 8

# ---------------------------------------------------------------------------
# 4-band status codes (16 canonical entries)
# ---------------------------------------------------------------------------
LMNK_OK = 0

LMNK_ERR_INVALID_ARGUMENT = -1
LMNK_ERR_NULL_POINTER = -2
LMNK_ERR_ALIGNMENT = -3
LMNK_ERR_STRUCT_SIZE = -4
LMNK_ERR_BUFFER_TOO_SMALL = -5
LMNK_ERR_PANIC_CAUGHT = -6
LMNK_ERR_POINTER_OVERLAP = -7

LMNK_ERR_INVALID_STATE = -10
LMNK_ERR_TOPOLOGY_INVALID = -11
LMNK_ERR_CAPACITY_EXHAUSTED = -12
LMNK_ERR_NOT_FOUND = -13
LMNK_ERR_POLICY_INVALID = -14

LMNK_ERR_VERSION_MISMATCH = -20
LMNK_ERR_CONTAINER_CORRUPTED = -21

LMNK_ERR_LOCAL_CONTAMINATION = -30

STATUS_CODES: dict[str, int] = {
    "LMNK_OK": LMNK_OK,
    "LMNK_ERR_INVALID_ARGUMENT": LMNK_ERR_INVALID_ARGUMENT,
    "LMNK_ERR_NULL_POINTER": LMNK_ERR_NULL_POINTER,
    "LMNK_ERR_ALIGNMENT": LMNK_ERR_ALIGNMENT,
    "LMNK_ERR_STRUCT_SIZE": LMNK_ERR_STRUCT_SIZE,
    "LMNK_ERR_BUFFER_TOO_SMALL": LMNK_ERR_BUFFER_TOO_SMALL,
    "LMNK_ERR_PANIC_CAUGHT": LMNK_ERR_PANIC_CAUGHT,
    "LMNK_ERR_POINTER_OVERLAP": LMNK_ERR_POINTER_OVERLAP,
    "LMNK_ERR_INVALID_STATE": LMNK_ERR_INVALID_STATE,
    "LMNK_ERR_TOPOLOGY_INVALID": LMNK_ERR_TOPOLOGY_INVALID,
    "LMNK_ERR_CAPACITY_EXHAUSTED": LMNK_ERR_CAPACITY_EXHAUSTED,
    "LMNK_ERR_NOT_FOUND": LMNK_ERR_NOT_FOUND,
    "LMNK_ERR_POLICY_INVALID": LMNK_ERR_POLICY_INVALID,
    "LMNK_ERR_VERSION_MISMATCH": LMNK_ERR_VERSION_MISMATCH,
    "LMNK_ERR_CONTAINER_CORRUPTED": LMNK_ERR_CONTAINER_CORRUPTED,
    "LMNK_ERR_LOCAL_CONTAMINATION": LMNK_ERR_LOCAL_CONTAMINATION,
}
STATUS_NAMES: dict[int, str] = {code: name for name, code in STATUS_CODES.items()}

# ---------------------------------------------------------------------------
# Capacities, fixed-point scales, and wire-layout constants
# ---------------------------------------------------------------------------
LMNK_MAX_PORTS = 16
LMNK_MAX_LANES = 8
LMNK_MAX_POLICY_CLAUSES = 16
LMNK_MAX_TAG_CLAUSES = 8
LMNK_TRACE_BANK_CAPACITY = 16
LMNK_BOUND_BANK_MAX_AXES = 8
LMNK_NO_LANE_SELECTED = 0xFF
LMNK_NO_SLOT_INDEX = 0xFFFF

LMNK_Q7_UNIT = 128
LMNK_Q7_MAX = 127
LMNK_Q15_UNIT = 32768
LMNK_EMA_SHIFT_MAX = 6
LMNK_DECAY_SHIFT_MAX = 7
LMNK_MIN_OVERLAP_BITS = 2
LMNK_FULL_CHANNEL_MASK = 0xFFFF
LMNK_FULL_SIG_MASK = 0xFFFFFFFF

# Lacuna, RejectFilter, Clearance, Shadow
LMNK_LACUNA_UNOBSERVED = 0
LMNK_LACUNA_INTERIOR = 1
LMNK_LACUNA_EXTERIOR = 2
LMNK_LACUNA_UNDEFINED = 3
LMNK_LANES4_ACTIVE_MASK_ALL = 0x0F

LMNK_REJECT_ALLOW = 0
LMNK_REJECT_MASK_UNOBSERVED = 1
LMNK_REJECT_VETO_UNDEFINED = 2

LMNK_SHADOW_MAX_BRANCHES = 4
LMNK_SHADOW_ZONE_PUBLIC_ONLY = 0
LMNK_SHADOW_ZONE_CONFINED = 1
LMNK_SHADOW_STATUS_SKIP = 0
LMNK_SHADOW_STATUS_NOMINAL = 1
LMNK_SHADOW_STATUS_EVALUATED = 2
LMNK_SHADOW_STATUS_UNDEFINED = 3
LMNK_SHADOW_BRANCH_FLAG_BYPASS_OK = 1 << 0
LMNK_SHADOW_BRANCH_FLAG_CONFINED = 1 << 1
LMNK_SHADOW_BRANCH_FLAG_VETOED = 1 << 2
LMNK_SHADOW_BRANCH_FLAG_MASKED = 1 << 3
LMNK_SHADOW_BRANCH_KNOWN_FLAGS = 0x0F
LMNK_SHADOW_NO_SELECTION = 0xFF

LMNK_CLEARANCE_NONE = 0
LMNK_CLEARANCE_OBSERVED = 1
LMNK_CLEARANCE_ACTION = 2
LMNK_CLEARANCE_COMMIT = 3

LMNK_PULSE_STATE_LACUNA_MASK = 0x03
LMNK_PULSE_STATE_CLEARANCE_SHIFT = 2
LMNK_PULSE_STATE_MASK = 0x0F

LMNK_TEMPORAL_KIND_TEMPORAL = 0
LMNK_TEMPORAL_KIND_TIMELESS = 1

LMNK_TENSION_KIND_NONE = 0
LMNK_TENSION_KIND_TEMPORAL_TIMELESS = 1
LMNK_TENSION_KIND_INTER_TIMELESS = 2
LMNK_TENSION_KIND_BRANCH_DIVERGENCE = 3
LMNK_TENSION_KIND_CLOCK_DRIFT = 4
LMNK_TENSION_KIND_UNOBSERVED_GAP = 5

LMNK_POLICY_TAG_SECRET = 1 << 0
LMNK_POLICY_TAG_UNTRUSTED_IN = 1 << 1
LMNK_POLICY_TAG_EGRESS_SINK = 1 << 2
LMNK_POLICY_TAG_DESTRUCTIVE = 1 << 3
LMNK_POLICY_TAG_PINNED_GUARD = 1 << 4
LMNK_POLICY_TAG_LOCAL_ONLY = 1 << 5
LMNK_POLICY_TAG_KNOWN_MASK = 0x3F
LMNK_POLICY_TAG_TAINTED_EGRESS_TRIAD = (
    LMNK_POLICY_TAG_SECRET | LMNK_POLICY_TAG_UNTRUSTED_IN | LMNK_POLICY_TAG_EGRESS_SINK
)

LMNK_RESTRICT_LOCAL_ONLY = 1 << 0
LMNK_RESTRICT_NO_EGRESS = 1 << 1
LMNK_RESTRICT_EPHEMERAL = 1 << 2
LMNK_RESTRICT_PINNED = 1 << 3
LMNK_RESTRICT_UPWARD_TAINT_MASK = (
    LMNK_RESTRICT_LOCAL_ONLY | LMNK_RESTRICT_NO_EGRESS | LMNK_RESTRICT_EPHEMERAL
)
LMNK_RESTRICT_KNOWN_MASK = 0x0F

LMNK_PORT_OBS_FLAG_CROSS_SPACE = 1 << 0
LMNK_PORT_OBS_FLAG_FAULT = 1 << 1
LMNK_PORT_OBS_FLAG_VETOED = 1 << 2
LMNK_PORT_OBS_FLAG_RESOLVED = 1 << 3
LMNK_PORT_OBS_FLAG_CROSS_KIND_TENSION = 1 << 4
LMNK_PORT_OBS_FLAG_TIMELESS_SOURCE = 1 << 5
LMNK_PORT_OBS_FLAG_MACRO_SPLIT = 1 << 6
LMNK_PORT_OBS_KNOWN_FLAGS = 0x7F

LMNK_PULSE_TRIGGER_NONE = 0
LMNK_PULSE_TRIGGER_JUNCTION_RESOLVED = 1
LMNK_PULSE_TRIGGER_RESIDUAL_EMITTED = 2
LMNK_PULSE_TRIGGER_BOUND_CONTRACTED = 3
LMNK_PULSE_TRIGGER_POLICY_VETO = 4
LMNK_PULSE_TRIGGER_FAULT = 5

LMNK_PULSE_FLAG_OBSERVED = 1 << 0
LMNK_PULSE_FLAG_FAULT = 1 << 1
LMNK_PULSE_FLAG_EXTERIOR_ALERT = 1 << 2
LMNK_PULSE_FLAG_NOMINAL_RETURN = 1 << 3
LMNK_PULSE_FLAG_POLICY_VETO = 1 << 4
LMNK_PULSE_FLAG_BOUND_CEILING = 1 << 5
LMNK_PULSE_FLAG_JUNCTION_ACTIVE = 1 << 6
LMNK_PULSE_FLAG_RESIDUAL_EMITTED = 1 << 7
LMNK_PULSE_FLAG_TIMELESS = 1 << 8
LMNK_PULSE_FLAG_CROSS_KIND_TENSION = 1 << 9
LMNK_PULSE_FLAG_CLOCK_DRIFT = 1 << 10
LMNK_PULSE_FLAG_TOPOLOGY_VIEW = 1 << 11
LMNK_PULSE_KNOWN_FLAGS = 0x0FFF

LMNK_TOPOLOGY_FLAG_ALLOW_BYPASS = 1 << 0
LMNK_TOPOLOGY_FLAG_TIMELESS = 1 << 1

LMNK_PORT_ROLE_ANCHOR = 1 << 0
LMNK_PORT_ROLE_SUBSPACE = 1 << 1
LMNK_PORT_ROLE_RESIDUAL = 1 << 2
LMNK_PORT_ROLE_TEMPORAL = 1 << 3
LMNK_PORT_ROLE_TIMELESS = 1 << 4
LMNK_PORT_ROLE_TOPOLOGY_VIEW = 1 << 5

LMNK_LANE_FLAG_BYPASS_OK = 1 << 0
LMNK_LANE_FLAG_EGRESS_PATH = 1 << 1

LMNK_DECISION_FLAG_EARLY_NOMINAL_RETURN = 1 << 0
LMNK_DECISION_FLAG_TURN_TAINT_VETOED = 1 << 1
LMNK_DECISION_FLAG_BYPASS_OK = 1 << 2

LMNK_KERNEL_MODE_STRICT = 0
LMNK_KERNEL_MODE_RESIDUAL = 1

LMNK_BOUND_FLAG_CEILING = 1 << 0
LMNK_BOUND_FLAG_FLOOR = 1 << 1
LMNK_BOUND_FLAG_FAULT = 1 << 2

LMNK_TRACE_SLOT_FLAG_OCCUPIED = 1 << 0

LMNK_TRACE_OP_INIT = 0
LMNK_TRACE_OP_DEPOSIT = 1
LMNK_TRACE_OP_RECALL = 2
LMNK_TRACE_OP_DECAY = 3

LMNK_BOUND_OP_INIT = 0
LMNK_BOUND_OP_OBSERVE = 1

LMNK_CONTAINER_SIGNATURE = 0x4B4E4D4C
LMNK_CONTAINER_FORMAT_VERSION_MAJOR = 0
LMNK_CONTAINER_FORMAT_VERSION_MINOR = 2
LMNK_CONTAINER_FORMAT_VERSION = 0x00000200
LMNK_CONTAINER_HEADER_BYTES = 64
LMNK_SECTION_ENTRY_BYTES = 16
LMNK_MAX_CONTAINER_SECTIONS = 32
LMNK_MAX_CONTAINER_BYTES = 64 * 1024 * 1024

LMNK_CONTAINER_PROFILE_STATE = 1
LMNK_CONTAINER_PROFILE_CACHE = 2
LMNK_CONTAINER_PROFILE_TRACE = 3
LMNK_CONTAINER_PROFILE_BASE = 4
LMNK_CONTAINER_PROFILE_FORK_MIN = 0x8000

LMNK_CONTAINER_FLAG_SNAPSHOT = 1 << 0
LMNK_CONTAINER_FLAG_COMPILED_CACHE = 1 << 1
LMNK_CONTAINER_FLAG_PORTABLE_PACKAGE = 1 << 2
LMNK_CONTAINER_FLAG_LOCAL = 1 << 3
LMNK_CONTAINER_KNOWN_FLAGS = 0x0F

LMNK_SECTION_TRACE_BANK = 1
LMNK_SECTION_BOUND_BANK = 2
LMNK_SECTION_KERNEL_STATE = 3
LMNK_SECTION_PROVENANCE = 4
LMNK_SECTION_CONTENT_HASH = 0xFF01
LMNK_SECTION_SIGNATURE = 0xFF02


# ---------------------------------------------------------------------------
# Pure inline helpers mirroring lmnk_types.h macros
# ---------------------------------------------------------------------------
def is_abi_compatible(runtime_hex: int, caller_hex: int) -> bool:
    """Asymmetric SemVer ABI compatibility check matching `lmnk_abi_is_compatible`."""
    runtime_major = runtime_hex & LMNK_ABI_COMPAT_MASK
    caller_major = caller_hex & LMNK_ABI_COMPAT_MASK
    if runtime_major != caller_major:
        return False
    runtime_minor = (runtime_hex >> 8) & 0xFF
    caller_minor = (caller_hex >> 8) & 0xFF
    if runtime_major == 0:
        return caller_minor == runtime_minor
    return caller_minor <= runtime_minor


def pack_lanes4(l0: int, l1: int, l2: int, l3: int) -> int:
    """Packs four 2-bit Lacuna codes into a single `uint8_t` matching `LMNK_PACK_LANES4`."""
    return ((l0 & 0x03) | ((l1 & 0x03) << 2) | ((l2 & 0x03) << 4) | ((l3 & 0x03) << 6)) & 0xFF


def pulse_state_lacuna(state_code: int) -> int:
    """Extracts the 2-bit Lacuna code from `lmnk_boundary_pulse_t.state_code`."""
    return state_code & LMNK_PULSE_STATE_LACUNA_MASK


def pulse_state_clearance(state_code: int) -> int:
    """Extracts the 2-bit Clearance code from `lmnk_boundary_pulse_t.state_code`."""
    return (state_code >> LMNK_PULSE_STATE_CLEARANCE_SHIFT) & LMNK_PULSE_STATE_LACUNA_MASK


# ---------------------------------------------------------------------------
# All 36 POD Structures (native ctypes.Structure, fixed-width fields only)
# ---------------------------------------------------------------------------
class LmnkPolicyClause(Structure):
    _fields_ = [
        ("watch_mask", c_uint16),
        ("bad_pattern", c_uint16),
    ]


class LmnkTagClause(Structure):
    _fields_ = [
        ("watch_mask", c_uint8),
        ("bad_pattern", c_uint8),
    ]


class LmnkScopeFrame(Structure):
    _fields_ = [
        ("focal_mask", c_uint16),
        ("read_mask", c_uint16),
        ("write_mask", c_uint16),
        ("reserved", c_uint16),
    ]


class LmnkPortObservation(Structure):
    _fields_ = [
        ("locality_sig", c_uint32),
        ("pressure_q15", c_uint16),
        ("reserved", c_uint16),
        ("lacuna_code", c_uint8),
        ("policy_tag", c_uint8),
        ("restrict_mask", c_uint8),
        ("conflict_q7", c_uint8),
        ("deficit_q7", c_uint8),
        ("confidence_q7", c_uint8),
        ("obs_flags", c_uint8),
        ("age_epochs", c_uint8),
    ]


class LmnkBoundaryPulse(Structure):
    _fields_ = [
        ("epoch_id", c_uint32),
        ("locality_sig", c_uint32),
        ("parent_delta_epochs", c_uint32),
        ("source_port_mask", c_uint16),
        ("selected_port_mask", c_uint16),
        ("dropped_port_mask", c_uint16),
        ("vetoed_clause_mask", c_uint16),
        ("egress_blocked_mask", c_uint16),
        ("pressure_q15", c_uint16),
        ("pressure_delta_q15", c_int16),
        ("pulse_flags", c_uint16),
        ("tension_port_mask", c_uint16),
        ("space_tag", c_uint16),
        ("active_lane_mask", c_uint8),
        ("primary_lane", c_uint8),
        ("tag_violation_mask", c_uint8),
        ("active_tag_mask", c_uint8),
        ("taint_restrict_mask", c_uint8),
        ("state_code", c_uint8),
        ("trigger_code", c_uint8),
        ("headroom_q7", c_uint8),
        ("deficit_q7", c_uint8),
        ("conflict_q7", c_uint8),
        ("residual_q7", c_uint8),
        ("verified_link_count", c_uint8),
        ("budget_remaining", c_uint8),
        ("confidence_q7", c_uint8),
        ("tension_q7", c_uint8),
        ("tension_kind", c_uint8),
        ("reserved", c_uint8 * 16),
    ]


class LmnkLacunaRuleTable(Structure):
    _fields_ = [("packed", c_uint8 * 64)]


class LmnkRejectFilter(Structure):
    _fields_ = [("packed", c_uint8 * 64)]


class LmnkPortSpec(Structure):
    _fields_ = [
        ("policy_tag", c_uint8),
        ("restrict_mask", c_uint8),
        ("role_flags", c_uint8),
        ("reserved", c_uint8),
    ]


class LmnkLaneSpec(Structure):
    _fields_ = [
        ("port_mask", c_uint16),
        ("required_mask", c_uint16),
        ("base_priority_q7", c_uint8),
        ("lane_flags", c_uint8),
        ("reserved", c_uint8 * 2),
    ]


class LmnkSpaceTopology(Structure):
    _fields_ = [
        ("valid_port_mask", c_uint16),
        ("pinned_port_mask", c_uint16),
        ("port_count", c_uint8),
        ("lane_count", c_uint8),
        ("flags", c_uint8),
        ("reserved", c_uint8),
        ("ports", LmnkPortSpec * LMNK_MAX_PORTS),
        ("lanes", LmnkLaneSpec * LMNK_MAX_LANES),
        ("policy_clauses", LmnkPolicyClause * LMNK_MAX_POLICY_CLAUSES),
        ("tag_clauses", LmnkTagClause * LMNK_MAX_TAG_CLAUSES),
    ]


class LmnkPhysicalBoundSpec(Structure):
    _fields_ = [
        ("ceiling_q15", c_uint16),
        ("floor_q15", c_uint16),
        ("ema_shift", c_uint8),
        ("recovery_q7", c_uint8),
        ("min_headroom_q7", c_uint8),
        ("reserved", c_uint8),
    ]


class LmnkResourceBound(Structure):
    _fields_ = [
        ("baseline_q15", c_uint16),
        ("headroom_q7", c_uint8),
        ("deficit_q7", c_uint8),
        ("status_flags", c_uint8),
        ("reserved", c_uint8 * 3),
    ]


class LmnkEnergyTrace(Structure):
    _fields_ = [
        ("level_q7", c_uint8),
        ("floor_q7", c_uint8),
        ("deposit_count", c_uint8),
        ("emit_count", c_uint8),
    ]


class LmnkKernelState(Structure):
    _fields_ = [
        ("epoch_id", c_uint32),
        ("resource_bound", LmnkResourceBound),
        ("residual_trace", LmnkEnergyTrace),
        ("reserved", c_uint8 * 4),
    ]


class LmnkResidualPolicy(Structure):
    _fields_ = [
        ("mode", c_uint8),
        ("decay_shift", c_uint8),
        ("emit_cost_q7", c_uint8),
        ("floor_q7", c_uint8),
    ]


class LmnkContactLens(Structure):
    _fields_ = [
        ("reference_sig", c_uint32),
        ("sig_band_mask", c_uint32),
        ("channel_mask", c_uint16),
        ("accept_roles", c_uint8),
        ("forbid_roles", c_uint8),
        ("accept_tags", c_uint8),
        ("forbid_tags", c_uint8),
        ("lens_flags", c_uint8),
        ("reserved", c_uint8),
    ]


class LmnkJunctionPolicy(Structure):
    _fields_ = [("tag_clauses", LmnkTagClause * LMNK_MAX_TAG_CLAUSES)]


class LmnkTraceSlot(Structure):
    _fields_ = [
        ("id", c_uint32),
        ("locality_sig", c_uint32),
        ("trace", LmnkEnergyTrace),
        ("policy_tag", c_uint8),
        ("restrict_mask", c_uint8),
        ("age_epochs", c_uint8),
        ("flags", c_uint8),
    ]


class LmnkBoundSummary(Structure):
    _fields_ = [
        ("min_headroom_q7", c_uint8),
        ("max_deficit_q7", c_uint8),
        ("bottleneck_axis", c_uint8),
        ("any_ceiling_or_fault", c_uint8),
        ("permit_irreversible", c_uint8),
        ("reserved", c_uint8 * 3),
    ]


class LmnkAbiInfo(Structure):
    _fields_ = [
        ("struct_size", c_uint32),
        ("abi_version_hex", c_uint32),
        ("capability_flags", c_uint64),
        ("container_signature", c_uint32),
        ("container_version_hex", c_uint32),
        ("size_port_observation", c_uint32),
        ("size_boundary_pulse", c_uint32),
        ("size_space_topology", c_uint32),
        ("size_kernel_state", c_uint32),
        ("size_trace_bank", c_uint32),
        ("size_bound_bank", c_uint32),
        ("size_rule_table", c_uint32),
        ("size_bound_summary", c_uint32),
        ("reserved_tail", c_uint64),
    ]

    @classmethod
    def init(cls) -> LmnkAbiInfo:
        obj = cls()
        obj.struct_size = sizeof(cls)
        return obj


class LmnkKernelPolicy(Structure):
    _fields_ = [
        ("struct_size", c_uint32),
        ("bound_spec", LmnkPhysicalBoundSpec),
        ("residual", LmnkResidualPolicy),
        ("contact_lens", LmnkContactLens),
        ("junction_policy", LmnkJunctionPolicy),
        ("step_budget_limit", c_uint8),
        ("reserved", c_uint8 * 7),
        ("reserved_tail", c_uint64),
    ]

    @classmethod
    def init(cls) -> LmnkKernelPolicy:
        obj = cls()
        obj.struct_size = sizeof(cls)
        return obj


class LmnkKernelStepParams(Structure):
    _fields_ = [
        ("struct_size", c_uint32),
        ("scope", LmnkScopeFrame),
        ("observations", LmnkPortObservation * LMNK_MAX_PORTS),
        ("load_sample_q15", c_uint16),
        ("external_fault", c_uint8),
        ("reserved", c_uint8),
        ("lane_scores_q7", c_uint8 * LMNK_MAX_LANES),
        ("reserved_tail", c_uint64),
    ]

    @classmethod
    def init(cls) -> LmnkKernelStepParams:
        obj = cls()
        obj.struct_size = sizeof(cls)
        return obj


class LmnkKernelStepDecision(Structure):
    _fields_ = [
        ("struct_size", c_uint32),
        ("resolved_port_mask", c_uint16),
        ("dropped_port_mask", c_uint16),
        ("egress_blocked_mask", c_uint16),
        ("candidate_mask", c_uint16),
        ("primary_lane", c_uint8),
        ("active_lane_mask", c_uint8),
        ("decision_flags", c_uint8),
        ("emitted_residual_q7", c_uint8),
        ("budget_remaining", c_uint8),
        ("junction_link_count", c_uint8),
        ("junction_vetoed_pairs", c_uint8),
        ("action_clearance_count", c_uint8),
        ("commit_clearance_count", c_uint8),
        ("reserved", c_uint8 * 3),
        ("reserved_tail", c_uint64),
    ]

    @classmethod
    def init(cls) -> LmnkKernelStepDecision:
        obj = cls()
        obj.struct_size = sizeof(cls)
        return obj


class LmnkPublicEvalParams(Structure):
    _fields_ = [
        ("struct_size", c_uint32),
        ("locality_sig", c_uint32),
        ("pressure_q15", c_uint16),
        ("load_sample_q15", c_uint16),
        ("raw_lanes4", c_uint8),
        ("policy_tag", c_uint8),
        ("restrict_mask", c_uint8),
        ("conflict_q7", c_uint8),
        ("deficit_q7", c_uint8),
        ("confidence_q7", c_uint8),
        ("external_fault", c_uint8),
        ("active_mask", c_uint8),
        ("reserved", c_uint8 * 4),
        ("reserved_tail", c_uint64),
    ]

    @classmethod
    def init(cls) -> LmnkPublicEvalParams:
        obj = cls()
        obj.struct_size = sizeof(cls)
        return obj


class LmnkTraceBank(Structure):
    _fields_ = [("slots", LmnkTraceSlot * LMNK_TRACE_BANK_CAPACITY)]


class LmnkTraceBankStepParams(Structure):
    _fields_ = [
        ("struct_size", c_uint32),
        ("op", c_uint32),
        ("id", c_uint32),
        ("locality_sig", c_uint32),
        ("sig_band_mask", c_uint32),
        ("policy_tag", c_uint8),
        ("restrict_mask", c_uint8),
        ("amount_q7", c_uint8),
        ("floor_q7", c_uint8),
        ("threshold_q7", c_uint8),
        ("emit_cost_q7", c_uint8),
        ("decay_shift", c_uint8),
        ("forbid_tags", c_uint8),
        ("forbid_restrict", c_uint8),
        ("reserved", c_uint8 * 3),
        ("reserved_tail", c_uint64),
    ]

    @classmethod
    def init(cls) -> LmnkTraceBankStepParams:
        obj = cls()
        obj.struct_size = sizeof(cls)
        return obj


class LmnkTraceBankStepResult(Structure):
    _fields_ = [
        ("struct_size", c_uint32),
        ("id", c_uint32),
        ("slot_index", c_uint16),
        ("active_count", c_uint16),
        ("pinned_count", c_uint16),
        ("reclaimed_count", c_uint16),
        ("found", c_uint8),
        ("emitted_q7", c_uint8),
        ("matched_bands", c_uint8),
        ("policy_tag", c_uint8),
        ("restrict_mask", c_uint8),
        ("reserved", c_uint8 * 3),
        ("reserved_tail", c_uint64),
    ]

    @classmethod
    def init(cls) -> LmnkTraceBankStepResult:
        obj = cls()
        obj.struct_size = sizeof(cls)
        return obj


class LmnkBoundBank(Structure):
    _fields_ = [
        ("axis_count", c_uint8),
        ("reserved", c_uint8 * 3),
        ("specs", LmnkPhysicalBoundSpec * LMNK_BOUND_BANK_MAX_AXES),
        ("bounds", LmnkResourceBound * LMNK_BOUND_BANK_MAX_AXES),
    ]


class LmnkBoundBankObserveParams(Structure):
    _fields_ = [
        ("struct_size", c_uint32),
        ("op", c_uint32),
        ("axis_count", c_uint8),
        ("reserved", c_uint8 * 3),
        ("specs", LmnkPhysicalBoundSpec * LMNK_BOUND_BANK_MAX_AXES),
        ("samples_q15", c_uint16 * LMNK_BOUND_BANK_MAX_AXES),
        ("fault_mask", c_uint8),
        ("reserved_pad", c_uint8 * 3),
        ("reserved_tail", c_uint64),
    ]

    @classmethod
    def init(cls) -> LmnkBoundBankObserveParams:
        obj = cls()
        obj.struct_size = sizeof(cls)
        return obj


class LmnkSectionInput(Structure):
    _fields_ = [
        ("payload", POINTER(c_uint8)),
        ("payload_len", c_size_t),
        ("kind", c_uint16),
        ("flags", c_uint16),
        ("reserved", c_uint32),
    ]


class LmnkContainerWriteParams(Structure):
    _fields_ = [
        ("struct_size", c_uint32),
        ("container_flags", c_uint32),
        ("topology_crc32", c_uint32),
        ("profile_kind", c_uint16),
        ("format_minor", c_uint16),
        ("domain_tag", c_uint64),
        ("reserved_tail", c_uint64),
    ]

    @classmethod
    def init(cls) -> LmnkContainerWriteParams:
        obj = cls()
        obj.struct_size = sizeof(cls)
        return obj


class LmnkContainerVerifyReport(Structure):
    _fields_ = [
        ("struct_size", c_uint32),
        ("signature", c_uint32),
        ("version", c_uint32),
        ("topology_crc32", c_uint32),
        ("container_flags", c_uint32),
        ("profile_kind", c_uint16),
        ("format_minor", c_uint16),
        ("total_size", c_uint64),
        ("domain_tag", c_uint64),
        ("header_crc32", c_uint32),
        ("section_table_crc32", c_uint32),
        ("section_count", c_uint16),
        ("is_local", c_uint8),
        ("is_portable", c_uint8),
        ("reserved", c_uint8 * 4),
        ("reserved_tail", c_uint64),
    ]

    @classmethod
    def init(cls) -> LmnkContainerVerifyReport:
        obj = cls()
        obj.struct_size = sizeof(cls)
        return obj


class LmnkContainerSectionView(Structure):
    _fields_ = [
        ("struct_size", c_uint32),
        ("kind", c_uint16),
        ("flags", c_uint16),
        ("offset", c_uint32),
        ("payload_len", c_uint32),
        ("reserved_tail", c_uint64),
    ]

    @classmethod
    def init(cls) -> LmnkContainerSectionView:
        obj = cls()
        obj.struct_size = sizeof(cls)
        return obj


class LmnkShadowBranch(Structure):
    _fields_ = [
        ("lacuna", c_uint8),
        ("flags", c_uint8),
        ("reserved", c_uint16),
        ("cost", c_uint32),
        ("branch_tag", c_uint32),
        ("reserved_tail", c_uint32),
    ]


class LmnkShadowSelectParams(Structure):
    _fields_ = [
        ("struct_size", c_uint32),
        ("zone_mode", c_uint8),
        ("active_mask", c_uint8),
        ("required_mask", c_uint8),
        ("flags", c_uint8),
        ("branches", LmnkShadowBranch * LMNK_SHADOW_MAX_BRANCHES),
        ("reserved_tail", c_uint64),
    ]

    @classmethod
    def init(cls) -> LmnkShadowSelectParams:
        obj = cls()
        obj.struct_size = sizeof(cls)
        return obj


class LmnkShadowVerdict(Structure):
    _fields_ = [
        ("struct_size", c_uint32),
        ("status", c_uint8),
        ("outcome_lacuna", c_uint8),
        ("selected_slot", c_uint8),
        ("why_rejected_mask", c_uint8),
        ("selected_cost", c_uint32),
        ("selected_branch_tag", c_uint32),
        ("reserved_tail", c_uint64),
    ]

    @classmethod
    def init(cls) -> LmnkShadowVerdict:
        obj = cls()
        obj.struct_size = sizeof(cls)
        return obj


POD_TYPES_BY_C_NAME: dict[str, type[Structure]] = {
    "lmnk_policy_clause_t": LmnkPolicyClause,
    "lmnk_tag_clause_t": LmnkTagClause,
    "lmnk_scope_frame_t": LmnkScopeFrame,
    "lmnk_port_observation_t": LmnkPortObservation,
    "lmnk_boundary_pulse_t": LmnkBoundaryPulse,
    "lmnk_lacuna_rule_table_t": LmnkLacunaRuleTable,
    "lmnk_reject_filter_t": LmnkRejectFilter,
    "lmnk_port_spec_t": LmnkPortSpec,
    "lmnk_lane_spec_t": LmnkLaneSpec,
    "lmnk_space_topology_t": LmnkSpaceTopology,
    "lmnk_physical_bound_spec_t": LmnkPhysicalBoundSpec,
    "lmnk_resource_bound_t": LmnkResourceBound,
    "lmnk_energy_trace_t": LmnkEnergyTrace,
    "lmnk_kernel_state_t": LmnkKernelState,
    "lmnk_residual_policy_t": LmnkResidualPolicy,
    "lmnk_contact_lens_t": LmnkContactLens,
    "lmnk_junction_policy_t": LmnkJunctionPolicy,
    "lmnk_trace_slot_t": LmnkTraceSlot,
    "lmnk_bound_summary_t": LmnkBoundSummary,
    "lmnk_abi_info_t": LmnkAbiInfo,
    "lmnk_kernel_policy_t": LmnkKernelPolicy,
    "lmnk_kernel_step_params_t": LmnkKernelStepParams,
    "lmnk_kernel_step_decision_t": LmnkKernelStepDecision,
    "lmnk_public_eval_params_t": LmnkPublicEvalParams,
    "lmnk_trace_bank_t": LmnkTraceBank,
    "lmnk_trace_bank_step_params_t": LmnkTraceBankStepParams,
    "lmnk_trace_bank_step_result_t": LmnkTraceBankStepResult,
    "lmnk_bound_bank_t": LmnkBoundBank,
    "lmnk_bound_bank_observe_params_t": LmnkBoundBankObserveParams,
    "lmnk_section_input_t": LmnkSectionInput,
    "lmnk_container_write_params_t": LmnkContainerWriteParams,
    "lmnk_container_verify_report_t": LmnkContainerVerifyReport,
    "lmnk_container_section_view_t": LmnkContainerSectionView,
    "lmnk_shadow_branch_t": LmnkShadowBranch,
    "lmnk_shadow_select_params_t": LmnkShadowSelectParams,
    "lmnk_shadow_verdict_t": LmnkShadowVerdict,
}

VERSIONED_POD_TYPES: tuple[type[Structure], ...] = (
    LmnkAbiInfo,
    LmnkKernelPolicy,
    LmnkKernelStepParams,
    LmnkKernelStepDecision,
    LmnkPublicEvalParams,
    LmnkTraceBankStepParams,
    LmnkTraceBankStepResult,
    LmnkBoundBankObserveParams,
    LmnkContainerWriteParams,
    LmnkContainerVerifyReport,
    LmnkContainerSectionView,
    LmnkShadowSelectParams,
    LmnkShadowVerdict,
)

EXPORT_SIGNATURES: dict[str, tuple[list[object], object]] = {
    "lmnk_abi_version_hex": ([], c_uint32),
    "lmnk_abi_version_string": ([], c_char_p),
    "lmnk_status_to_string": ([c_int32], c_char_p),
    "lmnk_abi_info": ([POINTER(LmnkAbiInfo)], c_int32),
    "lmnk_topology_validate": ([POINTER(LmnkSpaceTopology)], c_int32),
    "lmnk_topology_finalize": ([POINTER(LmnkSpaceTopology)], c_int32),
    "lmnk_kernel_state_init": ([c_uint16, c_uint8, POINTER(LmnkKernelState)], c_int32),
    "lmnk_kernel_step": (
        [
            POINTER(LmnkSpaceTopology),
            POINTER(LmnkKernelPolicy),
            POINTER(LmnkKernelState),
            POINTER(LmnkKernelStepParams),
            POINTER(LmnkBoundaryPulse),
            POINTER(LmnkKernelStepDecision),
        ],
        c_int32,
    ),
    "lmnk_eval_public_default": (
        [POINTER(LmnkPublicEvalParams), POINTER(LmnkBoundaryPulse)],
        c_int32,
    ),
    "lmnk_lacuna_table_validate": ([POINTER(LmnkLacunaRuleTable)], c_int32),
    "lmnk_lacuna_table_eval": (
        [POINTER(LmnkLacunaRuleTable), c_uint8, c_uint8, POINTER(c_uint8)],
        c_int32,
    ),
    "lmnk_lacuna_table_apply_reject": (
        [
            POINTER(LmnkLacunaRuleTable),
            POINTER(LmnkRejectFilter),
            POINTER(LmnkLacunaRuleTable),
        ],
        c_int32,
    ),
    "lmnk_shadow_select_best": (
        [POINTER(LmnkShadowSelectParams), POINTER(LmnkShadowVerdict)],
        c_int32,
    ),
    "lmnk_trace_bank_step": (
        [
            POINTER(LmnkTraceBank),
            POINTER(LmnkTraceBankStepParams),
            POINTER(LmnkTraceBankStepResult),
        ],
        c_int32,
    ),
    "lmnk_bound_bank_observe": (
        [
            POINTER(LmnkBoundBank),
            POINTER(LmnkBoundBankObserveParams),
            POINTER(LmnkBoundSummary),
        ],
        c_int32,
    ),
    "lmnk_container_write": (
        [
            POINTER(LmnkContainerWriteParams),
            POINTER(LmnkSectionInput),
            c_size_t,
            POINTER(c_uint8),
            c_size_t,
            POINTER(c_size_t),
        ],
        c_int32,
    ),
    "lmnk_container_verify": (
        [POINTER(c_uint8), c_size_t, POINTER(LmnkContainerVerifyReport)],
        c_int32,
    ),
    "lmnk_container_find_section": (
        [POINTER(c_uint8), c_size_t, c_uint16, POINTER(LmnkContainerSectionView)],
        c_int32,
    ),
}


def _platform_cdylib_filename() -> str:
    if sys.platform == "win32":
        return "liminika_ffi.dll"
    if sys.platform == "darwin":
        return "libliminika_ffi.dylib"
    return "libliminika_ffi.so"


def _validate_explicit_library_path(raw: str | os.PathLike[str]) -> Path:
    if isinstance(raw, (bytes, bytearray)) or not isinstance(raw, (str, os.PathLike)):
        raise TypeError(f"lib_path must be str or os.PathLike, got {type(raw).__name__}")
    text = os.fspath(raw)
    if not isinstance(text, str) or not text.strip():
        raise ValueError("lib_path must be a non-empty absolute path")
    candidate = Path(text)
    if not candidate.is_absolute():
        raise ValueError(
            f"lib_path must be an explicit absolute path (bare/relative names rejected): {text!r}"
        )
    if candidate.is_dir():
        raise IsADirectoryError(f"lib_path points to a directory, not a shared library: {text!r}")
    if not candidate.is_file():
        raise FileNotFoundError(f"LiminiKa shared library not found: {text!r}")
    resolved = candidate.resolve(strict=True)
    if not resolved.is_file():
        raise FileNotFoundError(f"Resolved library path is not a regular file: {str(resolved)!r}")
    return resolved


def resolve_library_path(lib_path: str | os.PathLike[str] | None = None) -> Path:
    """Resolves and validates an explicit absolute path to the `liminika_ffi` shared library."""
    if lib_path is not None:
        return _validate_explicit_library_path(lib_path)
    env_path = os.environ.get("LMNK_FFI_LIB")
    if env_path is not None:
        return _validate_explicit_library_path(env_path)

    parents = Path(__file__).resolve().parents
    filename = _platform_cdylib_filename()
    if len(parents) <= 4:
        raise FileNotFoundError(
            f"LiminiKa shared library `{filename}` not found (no repository root above package). "
            "Pass an explicit absolute `lib_path` or set `LMNK_FFI_LIB`."
        )
    repo_root = parents[4]
    candidates = [
        repo_root / "target" / "release" / filename,
        repo_root / "target" / "debug" / filename,
    ]
    for cand in candidates:
        if cand.is_file():
            return cand.resolve(strict=True)
    searched = ", ".join(str(p) for p in candidates)
    raise FileNotFoundError(
        f"LiminiKa shared library `{filename}` not found (checked {searched}). "
        "Run `cargo build --locked --release -p liminika-ffi`, pass an explicit absolute "
        "`lib_path`, or set `LMNK_FFI_LIB`."
    )


def load_raw_library(lib_path: str | os.PathLike[str] | None = None) -> ctypes.CDLL:
    """Loads `liminika_ffi` via `ctypes.CDLL`, binds all 18 exports, and verifies ABI version."""
    resolved = resolve_library_path(lib_path)
    if sys.platform == "win32" and hasattr(os, "add_dll_directory"):
        with os.add_dll_directory(str(resolved.parent)):
            lib = ctypes.CDLL(str(resolved))
    else:
        lib = ctypes.CDLL(str(resolved))

    for fn_name, (argtypes, restype) in EXPORT_SIGNATURES.items():
        fn = getattr(lib, fn_name)
        fn.argtypes = argtypes
        fn.restype = restype

    runtime_hex = int(lib.lmnk_abi_version_hex())
    if not is_abi_compatible(runtime_hex, LMNK_ABI_VERSION_HEX):
        raise RuntimeError(
            f"Incompatible LiminiKa C-ABI version: runtime=0x{runtime_hex:08X}, "
            f"bindings=0x{LMNK_ABI_VERSION_HEX:08X}"
        )
    return lib
