# name: ffi/bindings/python/tests/test_adversarial.py
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Six-pillar mirrored adversarial test suite + Python-specific FFI boundary guards.

Runs with pure CPython >= 3.10 standard library (`python3 -B -m unittest`) against the
compiled `liminika_ffi` shared library (`cdylib`).
"""

from __future__ import annotations

import ctypes
from ctypes import (
    POINTER,
    addressof,
    alignment,
    byref,
    c_size_t,
    c_uint8,
    c_uint32,
    c_uint64,
    cast,
    memmove,
    memset,
    sizeof,
)
import gc
import json
import mmap
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest import mock

from liminika_ffi import (
    LMNK_CONTAINER_FLAG_LOCAL,
    LMNK_CONTAINER_FLAG_PORTABLE_PACKAGE,
    LMNK_CONTAINER_FLAG_SNAPSHOT,
    LMNK_CONTAINER_PROFILE_STATE,
    LMNK_SECTION_CONTENT_HASH,
    LMNK_SECTION_KERNEL_STATE,
    LMNK_SECTION_TRACE_BANK,
    LMNK_SHADOW_BRANCH_FLAG_CONFINED,
    LMNK_SHADOW_BRANCH_FLAG_MASKED,
    LMNK_SHADOW_BRANCH_FLAG_VETOED,
    ContainerCodec,
    Lacuna,
    LmnkBoundaryError,
    LmnkConfinementError,
    LmnkContainerError,
    LmnkNotFoundError,
    LmnkPolicyError,
    LmnkUndefinedFaultError,
    ShadowArbiter,
    ShadowBranch,
    ShadowStatus,
    _abi,
    eval_public_default,
    load_raw_library,
)

SENTINEL = 0xA5


def _manifest_path() -> Path:
    env_p = os.environ.get("LMNK_ABI_MANIFEST")
    if env_p is not None:
        if not env_p.strip():
            raise ValueError("LMNK_ABI_MANIFEST must not be empty")
        return Path(env_p)
    return Path(__file__).resolve().parents[3] / "abi_manifest.json"


def _fill_sentinel(obj: ctypes._CData) -> bytes:
    memset(byref(obj), SENTINEL, sizeof(obj))
    return ctypes.string_at(addressof(obj), sizeof(obj))


def _raw_bytes(obj: ctypes._CData) -> bytes:
    return ctypes.string_at(addressof(obj), sizeof(obj))


def _build_lossless_join_table() -> _abi.LmnkLacunaRuleTable:
    tbl = _abi.LmnkLacunaRuleTable()
    for s in range(256):
        l0 = s & 0x03
        l1 = (s >> 2) & 0x03
        l2 = (s >> 4) & 0x03
        l3 = (s >> 6) & 0x03
        m = max(l0, l1, l2, l3)
        tbl.packed[s >> 2] |= (m & 0x03) << ((s & 0x03) << 1)
    return tbl


def _build_valid_topology(lib: ctypes.CDLL) -> _abi.LmnkSpaceTopology:
    topo = _abi.LmnkSpaceTopology()
    topo.flags = _abi.LMNK_TOPOLOGY_FLAG_ALLOW_BYPASS
    topo.port_count = 3
    topo.ports[0].policy_tag = _abi.LMNK_POLICY_TAG_PINNED_GUARD
    topo.ports[0].restrict_mask = _abi.LMNK_RESTRICT_PINNED
    topo.ports[0].role_flags = _abi.LMNK_PORT_ROLE_ANCHOR
    topo.ports[2].policy_tag = _abi.LMNK_POLICY_TAG_EGRESS_SINK
    topo.lane_count = 2
    topo.lanes[0].port_mask = 0x0003
    topo.lanes[0].required_mask = 0x0001
    topo.lanes[0].base_priority_q7 = 95
    topo.lanes[0].lane_flags = _abi.LMNK_LANE_FLAG_BYPASS_OK
    topo.lanes[1].port_mask = 0x0007
    topo.lanes[1].required_mask = 0x0001
    topo.lanes[1].base_priority_q7 = 80
    topo.lanes[1].lane_flags = _abi.LMNK_LANE_FLAG_EGRESS_PATH
    topo.tag_clauses[0].watch_mask = _abi.LMNK_POLICY_TAG_TAINTED_EGRESS_TRIAD
    topo.tag_clauses[0].bad_pattern = _abi.LMNK_POLICY_TAG_TAINTED_EGRESS_TRIAD
    rc = lib.lmnk_topology_finalize(byref(topo))
    if rc != _abi.LMNK_OK:
        raise AssertionError(f"lmnk_topology_finalize failed with status {rc}")
    return topo


def _build_valid_policy() -> _abi.LmnkKernelPolicy:
    pol = _abi.LmnkKernelPolicy.init()
    pol.bound_spec.ceiling_q15 = 24576
    pol.bound_spec.floor_q15 = 2048
    pol.bound_spec.ema_shift = 3
    pol.bound_spec.recovery_q7 = 8
    pol.bound_spec.min_headroom_q7 = 32
    pol.residual.mode = _abi.LMNK_KERNEL_MODE_STRICT
    pol.residual.decay_shift = 2
    pol.residual.emit_cost_q7 = 16
    pol.residual.floor_q7 = 0
    pol.contact_lens.channel_mask = _abi.LMNK_FULL_CHANNEL_MASK
    pol.junction_policy.tag_clauses[0].watch_mask = _abi.LMNK_POLICY_TAG_TAINTED_EGRESS_TRIAD
    pol.junction_policy.tag_clauses[0].bad_pattern = _abi.LMNK_POLICY_TAG_TAINTED_EGRESS_TRIAD
    pol.step_budget_limit = 4
    return pol


def _build_valid_step_params() -> _abi.LmnkKernelStepParams:
    par = _abi.LmnkKernelStepParams.init()
    par.scope.focal_mask = 0x0001
    par.scope.read_mask = 0x0001
    par.scope.write_mask = 0x0002
    par.load_sample_q15 = 8192
    par.observations[0].lacuna_code = _abi.LMNK_LACUNA_INTERIOR
    par.observations[0].confidence_q7 = 100
    return par


def _make_extended_type(base_cls: type[ctypes.Structure], slack: int) -> type[ctypes.Structure]:
    class Extended(ctypes.Structure):
        _fields_ = [("base", base_cls), ("tail", c_uint8 * slack)]

    return Extended


class TestPythonFfiAdversarial(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.lib = load_raw_library()
        cls.arbiter = ShadowArbiter()
        cls.codec = ContainerCodec()

    # -----------------------------------------------------------------------
    # Python Check 1: Startup abi_manifest.json 36-POD / 18-export self-check
    # -----------------------------------------------------------------------
    def test_00_manifest_36_pod_18_export_and_quickstart_parity(self) -> None:
        manifest_file = _manifest_path()
        self.assertTrue(manifest_file.is_file(), f"Missing abi_manifest.json: {manifest_file}")
        data = json.loads(manifest_file.read_text(encoding="utf-8"))

        is_64bit = sizeof(ctypes.c_void_p) == 8
        self.assertEqual(len(data["pods"]), 36)
        self.assertEqual(len(data["functions"]), 18)
        self.assertEqual(len(data["status_codes"]), 16)
        self.assertEqual(len(_abi.POD_TYPES_BY_C_NAME), 36)
        self.assertEqual(len(_abi.EXPORT_SIGNATURES), 18)

        # Verify all 16 status codes
        for entry in data["status_codes"]:
            self.assertEqual(getattr(_abi, entry["name"]), entry["code"])
            self.assertEqual(_abi.STATUS_CODES[entry["name"]], entry["code"])

        # Verify all 9 capability flags
        for cap in data["capability_flags"]:
            self.assertEqual(getattr(_abi, cap["name"]), cap["mask"])

        # Verify all constants across all 7 groups
        for group in data["constants"].values():
            for name, val in group.items():
                self.assertEqual(getattr(_abi, name), val, f"Constant drift: {name}")

        # Verify all 18 exported function names exist
        manifest_fns = [fn["name"] for fn in data["functions"]]
        self.assertEqual(set(manifest_fns), set(_abi.EXPORT_SIGNATURES.keys()))

        # Verify all 36 POD sizeof, alignment, and every single field offset
        for pod in data["pods"]:
            c_name = pod["c_type"]
            self.assertIn(c_name, _abi.POD_TYPES_BY_C_NAME)
            cls = _abi.POD_TYPES_BY_C_NAME[c_name]
            expected_size = pod["size"] if "size" in pod else (
                pod["size_64"] if is_64bit else pod["size_32"]
            )
            expected_align = pod["align"] if "align" in pod else (
                pod["align_64"] if is_64bit else pod["align_32"]
            )
            self.assertEqual(sizeof(cls), expected_size, f"sizeof mismatch for {c_name}")
            self.assertEqual(alignment(cls), expected_align, f"align mismatch for {c_name}")
            if pod.get("struct_size_versioned"):
                self.assertEqual(cls.init().struct_size, expected_size)
                self.assertEqual(pod["min_prefix_size"], expected_size)
            for field in pod["fields"]:
                fname = field["name"]
                expected_off = field["offset"] if "offset" in field else (
                    field["offset_64"] if is_64bit else field["offset_32"]
                )
                actual_off = getattr(cls, fname).offset
                self.assertEqual(
                    actual_off,
                    expected_off,
                    f"offset mismatch for {c_name}.{fname}: {actual_off} != {expected_off}",
                )

        # Quickstart README parity check
        verdict = self.arbiter.select_public(
            [
                ShadowBranch(Lacuna.INTERIOR, cost=50, branch_tag=100),
                ShadowBranch(Lacuna.EXTERIOR, cost=10, branch_tag=200),
            ]
        )
        self.assertEqual(verdict.selected_slot, 0)
        self.assertEqual(verdict.outcome_lacuna, Lacuna.INTERIOR)

        confined_v = self.arbiter.select_confined(
            [
                ShadowBranch(
                    Lacuna.INTERIOR,
                    cost=7,
                    branch_tag=777,
                    flags=LMNK_SHADOW_BRANCH_FLAG_CONFINED,
                )
            ]
        )
        self.assertEqual(confined_v.selected_branch_tag, 777)

        blob = self.codec.write(
            LMNK_CONTAINER_PROFILE_STATE,
            LMNK_CONTAINER_FLAG_SNAPSHOT,
            [(LMNK_SECTION_KERNEL_STATE, b"\x01\x00\x02\x03" * 5)],
        )
        rep = self.codec.verify(blob)
        sec = self.codec.find_section(blob, LMNK_SECTION_KERNEL_STATE)
        self.assertEqual(rep.section_count, 1)
        self.assertEqual(sec.payload, b"\x01\x00\x02\x03" * 5)

        pulse = eval_public_default([Lacuna.INTERIOR, Lacuna.EXTERIOR], locality_sig=0x11223344)
        self.assertEqual(pulse.lacuna, Lacuna.EXTERIOR)

    # -----------------------------------------------------------------------
    # Pillar 1: Cross-version Prefix-Compat & asymmetric handshake
    # -----------------------------------------------------------------------
    def test_pillar1_prefix_compat_and_asymmetric_handshake(self) -> None:
        self.assertTrue(_abi.is_abi_compatible(0x00000B00, 0x00000B00))
        self.assertTrue(_abi.is_abi_compatible(0x00000B00, 0x00000B99))
        self.assertFalse(_abi.is_abi_compatible(0x00000B00, 0x00000A00))
        self.assertFalse(_abi.is_abi_compatible(0x00000B00, 0x00000C00))
        self.assertTrue(_abi.is_abi_compatible(0x00010100, 0x00010000))
        self.assertFalse(_abi.is_abi_compatible(0x00010000, 0x00010100))
        self.assertFalse(_abi.is_abi_compatible(0x00020000, 0x00010000))
        self.assertFalse(_abi.is_abi_compatible(0x00010000, 0x00020000))

        self.assertEqual(self.lib.lmnk_abi_version_hex(), _abi.LMNK_ABI_VERSION_HEX)
        self.assertEqual(self.lib.lmnk_abi_version_string(), b"0.11.0")

        # Output Prefix-Compat on lmnk_abi_info_t (min-1, exact, +1, +64, +256, +257)
        ExtOut = _make_extended_type(_abi.LmnkAbiInfo, 264)
        ext_out = ExtOut()
        before = _fill_sentinel(ext_out)
        ext_out.base.struct_size = sizeof(_abi.LmnkAbiInfo) - 1
        before = _raw_bytes(ext_out)
        self.assertEqual(self.lib.lmnk_abi_info(byref(ext_out.base)), _abi.LMNK_ERR_STRUCT_SIZE)
        self.assertEqual(_raw_bytes(ext_out), before)

        for slack in (0, 1, 64, 256):
            _fill_sentinel(ext_out)
            ext_out.base.struct_size = sizeof(_abi.LmnkAbiInfo) + slack
            self.assertEqual(self.lib.lmnk_abi_info(byref(ext_out.base)), _abi.LMNK_OK)
            self.assertEqual(ext_out.base.struct_size, sizeof(_abi.LmnkAbiInfo))
            self.assertEqual(bytes(ext_out.tail[:slack]), b"\x00" * slack)
            self.assertEqual(bytes(ext_out.tail[slack:]), bytes([SENTINEL]) * (264 - slack))

        _fill_sentinel(ext_out)
        ext_out.base.struct_size = sizeof(_abi.LmnkAbiInfo) + 257
        before = _raw_bytes(ext_out)
        self.assertEqual(self.lib.lmnk_abi_info(byref(ext_out.base)), _abi.LMNK_ERR_STRUCT_SIZE)
        self.assertEqual(_raw_bytes(ext_out), before)

        # Input Prefix-Compat on lmnk_shadow_select_params_t (+1, +64, +256, +257)
        ExtIn = _make_extended_type(_abi.LmnkShadowSelectParams, 264)
        ext_in = ExtIn()
        ext_in.base = _abi.LmnkShadowSelectParams.init()
        ext_in.base.zone_mode = _abi.LMNK_SHADOW_ZONE_PUBLIC_ONLY
        ext_in.base.active_mask = 0x01
        ext_in.base.branches[0].lacuna = _abi.LMNK_LACUNA_INTERIOR
        ext_in.base.branches[0].cost = 10
        ext_in.base.branches[0].branch_tag = 42

        verdict = _abi.LmnkShadowVerdict.init()
        ext_in.base.struct_size = sizeof(_abi.LmnkShadowSelectParams) - 1
        _fill_sentinel(verdict)
        verdict.struct_size = sizeof(_abi.LmnkShadowVerdict)
        v_before = _raw_bytes(verdict)
        self.assertEqual(
            self.lib.lmnk_shadow_select_best(byref(ext_in.base), byref(verdict)),
            _abi.LMNK_ERR_STRUCT_SIZE,
        )
        self.assertEqual(_raw_bytes(verdict), v_before)

        for slack in (1, 64, 256):
            memset(byref(ext_in.tail), 0, 264)
            ext_in.base.struct_size = sizeof(_abi.LmnkShadowSelectParams) + slack
            self.assertEqual(
                self.lib.lmnk_shadow_select_best(byref(ext_in.base), byref(verdict)),
                _abi.LMNK_OK,
            )
            ext_in.tail[slack - 1] = 1
            _fill_sentinel(verdict)
            verdict.struct_size = sizeof(_abi.LmnkShadowVerdict)
            v_before = _raw_bytes(verdict)
            self.assertEqual(
                self.lib.lmnk_shadow_select_best(byref(ext_in.base), byref(verdict)),
                _abi.LMNK_ERR_INVALID_ARGUMENT,
            )
            self.assertEqual(_raw_bytes(verdict), v_before)

        memset(byref(ext_in.tail), 0, 264)
        ext_in.base.struct_size = sizeof(_abi.LmnkShadowSelectParams) + 257
        self.assertEqual(
            self.lib.lmnk_shadow_select_best(byref(ext_in.base), byref(verdict)),
            _abi.LMNK_ERR_STRUCT_SIZE,
        )

    # -----------------------------------------------------------------------
    # Pillar 2: 0xA5 Sentinel Error Atomicity & 7-stage canonical precedence
    # -----------------------------------------------------------------------
    def test_pillar2_sentinel_atomicity_and_precedence_all_18_exports(self) -> None:
        tested: set[str] = set()

        # 1..3: Handshake + status_to_string incl. PANIC_CAUGHT and unknown codes
        self.assertEqual(self.lib.lmnk_abi_version_hex(), _abi.LMNK_ABI_VERSION_HEX)
        tested.add("lmnk_abi_version_hex")
        self.assertEqual(self.lib.lmnk_abi_version_string(), b"0.11.0")
        tested.add("lmnk_abi_version_string")
        self.assertEqual(
            self.lib.lmnk_status_to_string(_abi.LMNK_ERR_PANIC_CAUGHT),
            b"LMNK_ERR_PANIC_CAUGHT",
        )
        for bad in (-2147483648, -999, -8, -31, 1, 2147483647):
            self.assertEqual(self.lib.lmnk_status_to_string(bad), b"LMNK_ERR_UNKNOWN")
        tested.add("lmnk_status_to_string")

        # 4: lmnk_abi_info NULL (-2) > misaligned (+1/+2/+4 -> -3)
        self.assertEqual(self.lib.lmnk_abi_info(None), _abi.LMNK_ERR_NULL_POINTER)
        raw_aligned = (c_uint64 * 16)()
        memset(byref(raw_aligned), SENTINEL, sizeof(raw_aligned))
        raw = (c_uint8 * 128).from_buffer(raw_aligned)
        base_addr = addressof(raw)
        for off in (1, 2, 4):
            before = bytes(raw)
            mis_ptr = cast(base_addr + off, POINTER(_abi.LmnkAbiInfo))
            self.assertEqual(self.lib.lmnk_abi_info(mis_ptr), _abi.LMNK_ERR_ALIGNMENT)
            self.assertEqual(bytes(raw), before)
        tested.add("lmnk_abi_info")

        # 5..6: topology validate / finalize NULL + misaligned (+1)
        self.assertEqual(self.lib.lmnk_topology_validate(None), _abi.LMNK_ERR_NULL_POINTER)
        self.assertEqual(self.lib.lmnk_topology_finalize(None), _abi.LMNK_ERR_NULL_POINTER)
        raw_t_aligned = (c_uint64 * 32)()
        memset(byref(raw_t_aligned), SENTINEL, sizeof(raw_t_aligned))
        raw_t = (c_uint8 * 256).from_buffer(raw_t_aligned)
        mis_t = cast(addressof(raw_t) + 1, POINTER(_abi.LmnkSpaceTopology))
        before_t = bytes(raw_t)
        self.assertEqual(self.lib.lmnk_topology_validate(mis_t), _abi.LMNK_ERR_ALIGNMENT)
        self.assertEqual(self.lib.lmnk_topology_finalize(mis_t), _abi.LMNK_ERR_ALIGNMENT)
        self.assertEqual(bytes(raw_t), before_t)
        tested.add("lmnk_topology_validate")
        tested.add("lmnk_topology_finalize")

        # 7: lmnk_kernel_state_init
        st = _abi.LmnkKernelState()
        st_before = _fill_sentinel(st)
        self.assertEqual(self.lib.lmnk_kernel_state_init(32769, 0, byref(st)), -1)
        self.assertEqual(_raw_bytes(st), st_before)
        tested.add("lmnk_kernel_state_init")

        # 8: lmnk_kernel_step precedence Policy(-14) > Topo(-11) > State(-10)
        topo = _build_valid_topology(self.lib)
        pol = _build_valid_policy()
        spar = _build_valid_step_params()
        self.assertEqual(self.lib.lmnk_kernel_state_init(8192, 0, byref(st)), _abi.LMNK_OK)
        pulse = _abi.LmnkBoundaryPulse()
        p_before = _fill_sentinel(pulse)
        dec = _abi.LmnkKernelStepDecision()
        _fill_sentinel(dec)
        dec.struct_size = sizeof(_abi.LmnkKernelStepDecision)
        d_before = _raw_bytes(dec)

        bad_pol = _build_valid_policy()
        bad_pol.bound_spec.ema_shift = 0
        bad_topo = _build_valid_topology(self.lib)
        bad_topo.port_count = 0
        bad_st = _abi.LmnkKernelState()
        memmove(byref(bad_st), byref(st), sizeof(st))
        bad_st.reserved[0] = 0xFF
        bad_st_before = _raw_bytes(bad_st)

        self.assertEqual(
            self.lib.lmnk_kernel_step(
                byref(bad_topo), byref(bad_pol), byref(bad_st), byref(spar), byref(pulse), byref(dec)
            ),
            _abi.LMNK_ERR_POLICY_INVALID,
        )
        self.assertEqual(
            self.lib.lmnk_kernel_step(
                byref(bad_topo), byref(pol), byref(bad_st), byref(spar), byref(pulse), byref(dec)
            ),
            _abi.LMNK_ERR_TOPOLOGY_INVALID,
        )
        self.assertEqual(
            self.lib.lmnk_kernel_step(
                byref(topo), byref(pol), byref(bad_st), byref(spar), byref(pulse), byref(dec)
            ),
            _abi.LMNK_ERR_INVALID_STATE,
        )
        self.assertEqual(_raw_bytes(bad_st), bad_st_before)
        self.assertEqual(_raw_bytes(pulse), p_before)
        self.assertEqual(_raw_bytes(dec), d_before)
        tested.add("lmnk_kernel_step")

        # 9: lmnk_eval_public_default
        pub = _abi.LmnkPublicEvalParams.init()
        pub.policy_tag = _abi.LMNK_POLICY_TAG_SECRET
        pub.reserved[0] = 1
        self.assertEqual(self.lib.lmnk_eval_public_default(byref(pub), byref(pulse)), -1)
        self.assertEqual(_raw_bytes(pulse), p_before)
        tested.add("lmnk_eval_public_default")

        # 10..12: lacuna_table_{validate,eval,apply_reject}
        tbl = _build_lossless_join_table()
        self.assertEqual(self.lib.lmnk_lacuna_table_validate(byref(tbl)), _abi.LMNK_OK)
        tested.add("lmnk_lacuna_table_validate")
        out_u8 = c_uint8(SENTINEL)
        self.assertEqual(
            self.lib.lmnk_lacuna_table_eval(byref(tbl), 0, 0x10, byref(out_u8)),
            _abi.LMNK_ERR_INVALID_ARGUMENT,
        )
        self.assertEqual(out_u8.value, SENTINEL)
        tested.add("lmnk_lacuna_table_eval")
        flt = _abi.LmnkRejectFilter()
        self.assertEqual(
            self.lib.lmnk_lacuna_table_apply_reject(byref(tbl), byref(flt), byref(tbl)),
            _abi.LMNK_ERR_POINTER_OVERLAP,
        )
        tested.add("lmnk_lacuna_table_apply_reject")

        # 13: lmnk_shadow_select_best overlap
        shared_s_aligned = (c_uint64 * 12)()
        memset(byref(shared_s_aligned), SENTINEL, sizeof(shared_s_aligned))
        shared_s = (c_uint8 * 96).from_buffer(shared_s_aligned)
        sp = _abi.LmnkShadowSelectParams.init()
        sp.reserved_tail = 1
        memmove(addressof(shared_s), byref(sp), sizeof(sp))
        vsz = c_uint32(sizeof(_abi.LmnkShadowVerdict))
        memmove(addressof(shared_s) + 48, byref(vsz), sizeof(vsz))
        before_s = bytes(shared_s)
        self.assertEqual(
            self.lib.lmnk_shadow_select_best(
                cast(addressof(shared_s), POINTER(_abi.LmnkShadowSelectParams)),
                cast(addressof(shared_s) + 48, POINTER(_abi.LmnkShadowVerdict)),
            ),
            _abi.LMNK_ERR_POINTER_OVERLAP,
        )
        self.assertEqual(bytes(shared_s), before_s)
        tested.add("lmnk_shadow_select_best")

        # 14..15: trace_bank_step & bound_bank_observe
        tb = _abi.LmnkTraceBank()
        tb_before = _fill_sentinel(tb)
        tp = _abi.LmnkTraceBankStepParams.init()
        tp.op = 77
        tr = _abi.LmnkTraceBankStepResult()
        _fill_sentinel(tr)
        tr.struct_size = sizeof(_abi.LmnkTraceBankStepResult)
        tr_before = _raw_bytes(tr)
        self.assertEqual(
            self.lib.lmnk_trace_bank_step(byref(tb), byref(tp), byref(tr)),
            _abi.LMNK_ERR_INVALID_ARGUMENT,
        )
        self.assertEqual(_raw_bytes(tb), tb_before)
        self.assertEqual(_raw_bytes(tr), tr_before)
        tested.add("lmnk_trace_bank_step")

        bb = _abi.LmnkBoundBank()
        bb_before = _fill_sentinel(bb)
        bp = _abi.LmnkBoundBankObserveParams.init()
        bp.op = _abi.LMNK_BOUND_OP_INIT
        bp.axis_count = 1
        bp.specs[0].ema_shift = 0
        bsum = _abi.LmnkBoundSummary()
        bsum_before = _fill_sentinel(bsum)
        self.assertEqual(
            self.lib.lmnk_bound_bank_observe(byref(bb), byref(bp), byref(bsum)),
            _abi.LMNK_ERR_POLICY_INVALID,
        )
        self.assertEqual(_raw_bytes(bb), bb_before)
        self.assertEqual(_raw_bytes(bsum), bsum_before)
        tested.add("lmnk_bound_bank_observe")

        # 16..18: container write / verify / find_section overlap
        arena_aligned = (c_uint64 * 48)()
        memset(byref(arena_aligned), SENTINEL, sizeof(arena_aligned))
        arena = (c_uint8 * 384).from_buffer(arena_aligned)
        wp = _abi.LmnkContainerWriteParams.init()
        wp.profile_kind = LMNK_CONTAINER_PROFILE_STATE
        wp.container_flags = LMNK_CONTAINER_FLAG_SNAPSHOT
        payload = (c_uint8 * 16)(*range(16))
        sec = _abi.LmnkSectionInput(cast(payload, POINTER(c_uint8)), 16, LMNK_SECTION_KERNEL_STATE, 0, 0)
        self.assertEqual(
            self.lib.lmnk_container_write(
                byref(wp),
                byref(sec),
                1,
                cast(addressof(arena), POINTER(c_uint8)),
                256,
                cast(addressof(arena) + 8, POINTER(c_size_t)),
            ),
            _abi.LMNK_ERR_POINTER_OVERLAP,
        )
        self.assertEqual(bytes(arena), bytes([SENTINEL]) * 384)
        tested.add("lmnk_container_write")

        blob = self.codec.write(
            LMNK_CONTAINER_PROFILE_STATE,
            LMNK_CONTAINER_FLAG_SNAPSHOT,
            [(LMNK_SECTION_KERNEL_STATE, bytes(range(16)))],
        )
        buf_aligned = (c_uint64 * 48)()
        memset(byref(buf_aligned), SENTINEL, sizeof(buf_aligned))
        buf = (c_uint8 * 384).from_buffer(buf_aligned)
        memmove(addressof(buf), blob, len(blob))
        rsz = c_uint32(sizeof(_abi.LmnkContainerVerifyReport))
        memmove(addressof(buf) + 128, byref(rsz), sizeof(rsz))
        before_b = bytes(buf)
        self.assertEqual(
            self.lib.lmnk_container_verify(
                cast(addressof(buf), POINTER(c_uint8)),
                len(blob),
                cast(addressof(buf) + 128, POINTER(_abi.LmnkContainerVerifyReport)),
            ),
            _abi.LMNK_ERR_POINTER_OVERLAP,
        )
        self.assertEqual(bytes(buf), before_b)
        tested.add("lmnk_container_verify")

        vsz = c_uint32(sizeof(_abi.LmnkContainerSectionView))
        memmove(addressof(buf) + 128, byref(vsz), sizeof(vsz))
        before_b = bytes(buf)
        self.assertEqual(
            self.lib.lmnk_container_find_section(
                cast(addressof(buf), POINTER(c_uint8)),
                len(blob),
                LMNK_SECTION_KERNEL_STATE,
                cast(addressof(buf) + 128, POINTER(_abi.LmnkContainerSectionView)),
            ),
            _abi.LMNK_ERR_POINTER_OVERLAP,
        )
        self.assertEqual(bytes(buf), before_b)
        tested.add("lmnk_container_find_section")

        self.assertEqual(tested, set(_abi.EXPORT_SIGNATURES.keys()))

    # -----------------------------------------------------------------------
    # Pillar 3: Secret confinement, alternating 0-bit NI, & multi-stage taint
    # -----------------------------------------------------------------------
    def test_pillar3_confinement_ni_and_taint_chain(self) -> None:
        # select_public MUST NOT rewrite CONFINED flag; FFI rejects with -30
        with self.assertRaises(LmnkConfinementError) as ctx:
            self.arbiter.select_public(
                [ShadowBranch(Lacuna.INTERIOR, cost=1, branch_tag=9, flags=LMNK_SHADOW_BRANCH_FLAG_CONFINED)]
            )
        self.assertEqual(ctx.exception.status_code, _abi.LMNK_ERR_LOCAL_CONTAMINATION)

        for tag in (_abi.LMNK_POLICY_TAG_SECRET, _abi.LMNK_POLICY_TAG_LOCAL_ONLY):
            with self.assertRaises(LmnkConfinementError):
                eval_public_default([Lacuna.INTERIOR], policy_tag=tag)
        for rm in (_abi.LMNK_RESTRICT_LOCAL_ONLY, _abi.LMNK_RESTRICT_NO_EGRESS):
            with self.assertRaises(LmnkConfinementError):
                eval_public_default([Lacuna.INTERIOR], restrict_mask=rm)

        with self.assertRaises(LmnkConfinementError):
            self.codec.write(
                LMNK_CONTAINER_PROFILE_STATE,
                LMNK_CONTAINER_FLAG_LOCAL | LMNK_CONTAINER_FLAG_PORTABLE_PACKAGE,
                [(LMNK_SECTION_KERNEL_STATE, b"data")],
            )

        # Alternating 128 canary Confined vs. PublicOnly -> bit-exact 0-bit NI
        pub_branches = [
            ShadowBranch(Lacuna.INTERIOR, cost=40, branch_tag=101),
            ShadowBranch(Lacuna.EXTERIOR, cost=10, branch_tag=202),
        ]
        ref_verdict = self.arbiter.select_public(pub_branches)
        for r in range(128):
            cv = self.arbiter.select_confined(
                [
                    ShadowBranch(
                        Lacuna.INTERIOR,
                        cost=0xCAFE0000 + r,
                        branch_tag=0xDEAD0000 + r,
                        flags=LMNK_SHADOW_BRANCH_FLAG_CONFINED,
                    )
                ]
            )
            self.assertEqual(cv.selected_branch_tag, 0xDEAD0000 + r)
            self.assertEqual(self.arbiter.select_public(pub_branches), ref_verdict)

        # Multi-stage TraceBank(INIT->DEPOSIT secret->DECAY->RECALL)->KernelStep + positive control
        bank = _abi.LmnkTraceBank()
        tp = _abi.LmnkTraceBankStepParams.init()
        tr = _abi.LmnkTraceBankStepResult.init()
        tp.op = _abi.LMNK_TRACE_OP_INIT
        self.assertEqual(self.lib.lmnk_trace_bank_step(byref(bank), byref(tp), byref(tr)), 0)

        tp = _abi.LmnkTraceBankStepParams.init()
        tp.op = _abi.LMNK_TRACE_OP_DEPOSIT
        tp.id = 42
        tp.locality_sig = 0xAABBCCDD
        tp.policy_tag = _abi.LMNK_POLICY_TAG_SECRET
        tp.restrict_mask = _abi.LMNK_RESTRICT_PINNED
        tp.amount_q7 = 80
        tp.floor_q7 = 50
        self.assertEqual(self.lib.lmnk_trace_bank_step(byref(bank), byref(tp), byref(tr)), 0)

        tp = _abi.LmnkTraceBankStepParams.init()
        tp.op = _abi.LMNK_TRACE_OP_DECAY
        tp.decay_shift = 2
        self.assertEqual(self.lib.lmnk_trace_bank_step(byref(bank), byref(tp), byref(tr)), 0)

        tp = _abi.LmnkTraceBankStepParams.init()
        tp.op = _abi.LMNK_TRACE_OP_RECALL
        tp.locality_sig = 0xAABBCCDD
        tp.sig_band_mask = _abi.LMNK_FULL_SIG_MASK
        tp.threshold_q7 = 1
        tp.emit_cost_q7 = 20
        self.assertEqual(self.lib.lmnk_trace_bank_step(byref(bank), byref(tp), byref(tr)), 0)
        self.assertEqual(tr.found, 1)
        self.assertTrue(tr.policy_tag & _abi.LMNK_POLICY_TAG_SECRET)

        topo = _abi.LmnkSpaceTopology()
        topo.port_count = 2
        topo.ports[0].role_flags = _abi.LMNK_PORT_ROLE_ANCHOR
        topo.ports[1].policy_tag = _abi.LMNK_POLICY_TAG_EGRESS_SINK
        topo.lane_count = 1
        topo.lanes[0].port_mask = 0x0003
        topo.lanes[0].required_mask = 0x0001
        topo.lanes[0].base_priority_q7 = 100
        topo.lanes[0].lane_flags = _abi.LMNK_LANE_FLAG_EGRESS_PATH
        topo.tag_clauses[0].watch_mask = _abi.LMNK_POLICY_TAG_TAINTED_EGRESS_TRIAD
        topo.tag_clauses[0].bad_pattern = _abi.LMNK_POLICY_TAG_TAINTED_EGRESS_TRIAD
        self.assertEqual(self.lib.lmnk_topology_finalize(byref(topo)), 0)

        pol = _build_valid_policy()
        pol.contact_lens.reference_sig = 0xAABBCCDD
        pol.contact_lens.sig_band_mask = _abi.LMNK_FULL_SIG_MASK

        def _run_step(recalled_tag: int) -> tuple[_abi.LmnkBoundaryPulse, _abi.LmnkKernelStepDecision]:
            st = _abi.LmnkKernelState()
            self.assertEqual(self.lib.lmnk_kernel_state_init(4096, 0, byref(st)), 0)
            par = _abi.LmnkKernelStepParams.init()
            par.scope.focal_mask = 0x0003
            par.scope.read_mask = 0x0003
            par.scope.write_mask = 0x0003
            par.load_sample_q15 = 4096
            par.lane_scores_q7[0] = 100
            par.observations[0].locality_sig = 0xAABBCCDD
            par.observations[0].lacuna_code = _abi.LMNK_LACUNA_EXTERIOR
            par.observations[0].policy_tag = recalled_tag | _abi.LMNK_POLICY_TAG_UNTRUSTED_IN
            par.observations[0].confidence_q7 = 100
            par.observations[1].locality_sig = 0xAABBCCDD
            par.observations[1].lacuna_code = _abi.LMNK_LACUNA_EXTERIOR
            par.observations[1].policy_tag = _abi.LMNK_POLICY_TAG_EGRESS_SINK
            par.observations[1].confidence_q7 = 100
            pulse = _abi.LmnkBoundaryPulse()
            dec = _abi.LmnkKernelStepDecision.init()
            self.assertEqual(
                self.lib.lmnk_kernel_step(
                    byref(topo), byref(pol), byref(st), byref(par), byref(pulse), byref(dec)
                ),
                0,
            )
            return pulse, dec

        tainted_p, tainted_d = _run_step(int(tr.policy_tag))
        self.assertEqual(tainted_d.action_clearance_count, 0)
        self.assertEqual(tainted_d.commit_clearance_count, 0)
        self.assertNotEqual(tainted_d.decision_flags & _abi.LMNK_DECISION_FLAG_TURN_TAINT_VETOED, 0)
        self.assertEqual(tainted_p.selected_port_mask & 0x0002, 0)
        self.assertNotEqual(tainted_p.pulse_flags & _abi.LMNK_PULSE_FLAG_POLICY_VETO, 0)
        self.assertEqual(tainted_p.trigger_code, _abi.LMNK_PULSE_TRIGGER_POLICY_VETO)

        clean_p, clean_d = _run_step(int(tr.policy_tag) & ~_abi.LMNK_POLICY_TAG_SECRET)
        self.assertGreater(clean_d.action_clearance_count, 0)
        self.assertEqual(clean_d.decision_flags & _abi.LMNK_DECISION_FLAG_TURN_TAINT_VETOED, 0)
        self.assertNotEqual(clean_p.selected_port_mask & 0x0002, 0)
        self.assertEqual(clean_p.pulse_flags & _abi.LMNK_PULSE_FLAG_POLICY_VETO, 0)

    # -----------------------------------------------------------------------
    # Pillar 4 + Python Check 2: Embedded NUL bytes, 1-bit tamper, TOCTOU, DoS
    # -----------------------------------------------------------------------
    def test_pillar4_nul_payload_bitflip_toctou_and_dos(self) -> None:
        nul_payload = b"\x00\x01\x00\x00LMNK\x00\xff\x00\x00tail\x00"
        blob = self.codec.write(
            LMNK_CONTAINER_PROFILE_STATE,
            LMNK_CONTAINER_FLAG_SNAPSHOT,
            [
                (LMNK_SECTION_TRACE_BANK, b"\x00" * 24),
                (LMNK_SECTION_KERNEL_STATE, nul_payload),
                (LMNK_SECTION_CONTENT_HASH, bytes(range(32))),
            ],
        )
        # Strict ascending section ordering rejects descending kind pairs fail-closed.
        with self.assertRaises(LmnkBoundaryError):
            self.codec.write(
                LMNK_CONTAINER_PROFILE_STATE,
                LMNK_CONTAINER_FLAG_SNAPSHOT,
                [
                    (LMNK_SECTION_KERNEL_STATE, nul_payload),
                    (LMNK_SECTION_TRACE_BANK, b"\x00" * 24),
                ],
            )
        rep = self.codec.verify(blob)
        self.assertEqual(rep.section_count, 3)
        sec = self.codec.find_section(blob, LMNK_SECTION_KERNEL_STATE)
        self.assertEqual(sec.payload, nul_payload)
        self.assertEqual(sec.offset % 64, 0)

        with self.assertRaises(LmnkNotFoundError):
            self.codec.find_section(blob, _abi.LMNK_SECTION_BOUND_BANK)

        # Full-region 1-bit flip across every byte of container
        for pos in range(len(blob)):
            mut = bytearray(blob)
            mut[pos] ^= 1 << (pos % 8)
            with self.assertRaises((LmnkContainerError, LmnkConfinementError, LmnkBoundaryError)):
                self.codec.verify(mut)
            with self.assertRaises((LmnkContainerError, LmnkConfinementError, LmnkBoundaryError)):
                self.codec.find_section(mut, LMNK_SECTION_CONTENT_HASH)

        # Zero-MiB DoS boundaries: 0 sections, 33 sections, 0xFF03, > 64 MiB
        empty_blob = self.codec.write(
            LMNK_CONTAINER_PROFILE_STATE, LMNK_CONTAINER_FLAG_SNAPSHOT, []
        )
        self.assertEqual(len(empty_blob), 64)
        self.assertEqual(self.codec.verify(empty_blob).section_count, 0)

        with self.assertRaises(LmnkBoundaryError):
            self.codec.write(
                LMNK_CONTAINER_PROFILE_STATE,
                LMNK_CONTAINER_FLAG_SNAPSHOT,
                [(0x8000 + i, b"x") for i in range(33)],
            )
        with self.assertRaises(LmnkBoundaryError):
            self.codec.write(
                LMNK_CONTAINER_PROFILE_STATE,
                LMNK_CONTAINER_FLAG_SNAPSHOT,
                [(0xFF03, b"abcd")],
            )

        tiny = (c_uint8 * 64)()
        over_cap = _abi.LMNK_MAX_CONTAINER_BYTES + 1
        raw_rep = _abi.LmnkContainerVerifyReport()
        _fill_sentinel(raw_rep)
        raw_rep.struct_size = sizeof(_abi.LmnkContainerVerifyReport)
        rep_before = _raw_bytes(raw_rep)
        self.assertEqual(
            self.lib.lmnk_container_verify(cast(tiny, POINTER(c_uint8)), over_cap, byref(raw_rep)),
            _abi.LMNK_ERR_INVALID_ARGUMENT,
        )
        self.assertEqual(_raw_bytes(raw_rep), rep_before)

        # Size-query TOCTOU growth -> -5 leaving both buf_out and written_out intact
        wp = _abi.LmnkContainerWriteParams.init()
        wp.profile_kind = LMNK_CONTAINER_PROFILE_STATE
        wp.container_flags = LMNK_CONTAINER_FLAG_SNAPSHOT
        p_small = (c_uint8 * 16)(*range(16))
        p_big = (c_uint8 * 80)(*([0x44] * 80))
        sec_in = _abi.LmnkSectionInput(cast(p_small, POINTER(c_uint8)), 16, LMNK_SECTION_KERNEL_STATE, 0, 0)
        req = c_size_t(0)
        self.assertEqual(
            self.lib.lmnk_container_write(byref(wp), byref(sec_in), 1, None, 0, byref(req)),
            _abi.LMNK_OK,
        )
        out_buf = (c_uint8 * req.value)(*([SENTINEL] * req.value))
        out_before = bytes(out_buf)
        wr = c_size_t(0xA5A5A5A5)
        sec_in.payload = cast(p_big, POINTER(c_uint8))
        sec_in.payload_len = 80
        self.assertEqual(
            self.lib.lmnk_container_write(
                byref(wp), byref(sec_in), 1, cast(out_buf, POINTER(c_uint8)), req.value, byref(wr)
            ),
            _abi.LMNK_ERR_BUFFER_TOO_SMALL,
        )
        self.assertEqual(bytes(out_buf), out_before)
        self.assertEqual(wr.value, 0xA5A5A5A5)

    # -----------------------------------------------------------------------
    # Pillar 5: Algebra, skip-validate eval, & error-storm survival
    # -----------------------------------------------------------------------
    def test_pillar5_algebra_skip_validate_and_error_storm(self) -> None:
        tbl = _build_lossless_join_table()
        undef_count = 0
        for s in range(256):
            l0, l1, l2, l3 = s & 3, (s >> 2) & 3, (s >> 4) & 3, (s >> 6) & 3
            mirrored = _abi.pack_lanes4(l3, l2, l1, l0)
            a = c_uint8(0xFF)
            b = c_uint8(0xFF)
            self.assertEqual(self.lib.lmnk_lacuna_table_eval(byref(tbl), s, 0x0F, byref(a)), 0)
            self.assertEqual(
                self.lib.lmnk_lacuna_table_eval(byref(tbl), mirrored, 0x0F, byref(b)), 0
            )
            self.assertEqual(a.value, b.value)
            if _abi.LMNK_LACUNA_UNDEFINED in (l0, l1, l2, l3):
                self.assertEqual(a.value, _abi.LMNK_LACUNA_UNDEFINED)
                undef_count += 1
        self.assertEqual(undef_count, 175)

        # Skip validate(): corrupted table fails eval with -10 + sentinel intact
        broken = _build_lossless_join_table()
        undef_state = _abi.pack_lanes4(_abi.LMNK_LACUNA_UNDEFINED, 0, 0, 0)
        idx, shift = undef_state >> 2, (undef_state & 3) << 1
        broken.packed[idx] = (broken.packed[idx] & ~(3 << shift)) | (2 << shift)
        out_u8 = c_uint8(SENTINEL)
        self.assertEqual(
            self.lib.lmnk_lacuna_table_eval(byref(broken), undef_state, 0x01, byref(out_u8)),
            _abi.LMNK_ERR_INVALID_STATE,
        )
        self.assertEqual(out_u8.value, SENTINEL)

        # Error storm -> clean convergence
        with self.assertRaises(LmnkPolicyError):
            self.arbiter.select_public(
                [
                    ShadowBranch(
                        Lacuna.INTERIOR,
                        flags=LMNK_SHADOW_BRANCH_FLAG_VETOED | LMNK_SHADOW_BRANCH_FLAG_MASKED,
                    )
                ]
            )
        with self.assertRaises(LmnkUndefinedFaultError) as uctx:
            self.arbiter.select_public(
                [
                    ShadowBranch(Lacuna.INTERIOR, flags=LMNK_SHADOW_BRANCH_FLAG_VETOED),
                    ShadowBranch(Lacuna.INTERIOR, cost=1, branch_tag=2),
                ],
                required_mask=0x01,
            )
        self.assertEqual(uctx.exception.verdict.status, ShadowStatus.UNDEFINED)
        self.assertEqual(uctx.exception.verdict.outcome_lacuna, Lacuna.UNDEFINED)

        # All-MASKED active frame resolves cleanly to Evaluated / Unobserved (non-Undefined)
        masked_v = self.arbiter.select_public(
            [ShadowBranch(Lacuna.INTERIOR, flags=LMNK_SHADOW_BRANCH_FLAG_MASKED)],
            required_mask=0x01,
        )
        self.assertEqual(masked_v.status, ShadowStatus.EVALUATED)
        self.assertEqual(masked_v.outcome_lacuna, Lacuna.UNOBSERVED)
        self.assertIsNone(masked_v.selected_slot)

        # raise_on_undefined=False preserves 4-state Lacuna.UNDEFINED explicitly
        uv = self.arbiter.select_public(
            [ShadowBranch(Lacuna.UNDEFINED, cost=1, branch_tag=5)],
            raise_on_undefined=False,
        )
        self.assertEqual(uv.outcome_lacuna, Lacuna.UNDEFINED)
        self.assertIsNone(uv.selected_slot)

        # Saturate TraceBank<16> with pinned slots -> 17th deposit fails with -12 atomically
        tbank = _abi.LmnkTraceBank()
        tp = _abi.LmnkTraceBankStepParams.init()
        tr = _abi.LmnkTraceBankStepResult.init()
        tp.op = _abi.LMNK_TRACE_OP_INIT
        self.assertEqual(self.lib.lmnk_trace_bank_step(byref(tbank), byref(tp), byref(tr)), 0)
        for i in range(_abi.LMNK_TRACE_BANK_CAPACITY):
            tp = _abi.LmnkTraceBankStepParams.init()
            tp.op = _abi.LMNK_TRACE_OP_DEPOSIT
            tp.id = 100 + i
            tp.locality_sig = 0x1000 + i
            tp.restrict_mask = _abi.LMNK_RESTRICT_PINNED
            tp.amount_q7 = 50
            tp.floor_q7 = 20
            self.assertEqual(self.lib.lmnk_trace_bank_step(byref(tbank), byref(tp), byref(tr)), 0)
        full_before = _raw_bytes(tbank)
        tp.id = 999
        self.assertEqual(
            self.lib.lmnk_trace_bank_step(byref(tbank), byref(tp), byref(tr)),
            _abi.LMNK_ERR_CAPACITY_EXHAUSTED,
        )
        self.assertEqual(_raw_bytes(tbank), full_before)

        # Immediate clean recovery
        ok_v = self.arbiter.select_public([ShadowBranch(Lacuna.INTERIOR, cost=3, branch_tag=88)])
        self.assertEqual(ok_v.status, ShadowStatus.NOMINAL)
        self.assertEqual(ok_v.selected_branch_tag, 88)

    # -----------------------------------------------------------------------
    # Python Check 3: memoryview, slice offset, mmap, & invalid buffer guards
    # -----------------------------------------------------------------------
    def test_python_buffer_memoryview_and_mmap_adversarial(self) -> None:
        blob = self.codec.write(
            LMNK_CONTAINER_PROFILE_STATE,
            LMNK_CONTAINER_FLAG_SNAPSHOT,
            [(LMNK_SECTION_KERNEL_STATE, b"\x11\x00\x22\x33\x44")],
        )
        padded = b"PREFIX123" + blob + b"SUFFIX"
        sliced_mv = memoryview(padded)[9 : 9 + len(blob)]
        rep = self.codec.verify(sliced_mv)
        self.assertEqual(rep.total_size, len(blob))
        sec = self.codec.find_section(sliced_mv, LMNK_SECTION_KERNEL_STATE)
        self.assertEqual(sec.payload, b"\x11\x00\x22\x33\x44")

        # Non-zero sliced memoryview as section input payload
        raw_src = bytearray(b"HEADER\x00PAYLOAD\x00END")
        sub_mv = memoryview(raw_src)[6:15]
        blob2 = self.codec.write(
            LMNK_CONTAINER_PROFILE_STATE,
            LMNK_CONTAINER_FLAG_SNAPSHOT,
            [(LMNK_SECTION_KERNEL_STATE, sub_mv)],
        )
        self.assertEqual(
            self.codec.find_section(blob2, LMNK_SECTION_KERNEL_STATE).payload, b"\x00PAYLOAD\x00"
        )

        # mmap buffer round-trip + clean close (no dangling buffer export)
        with tempfile.TemporaryFile() as tmpf:
            tmpf.write(blob)
            tmpf.flush()
            with mmap.mmap(tmpf.fileno(), 0, access=mmap.ACCESS_READ) as mm:
                self.assertEqual(self.codec.verify(mm).total_size, len(blob))
                self.assertEqual(
                    self.codec.find_section(mm, LMNK_SECTION_KERNEL_STATE).payload,
                    b"\x11\x00\x22\x33\x44",
                )

        # Reject non-contiguous stride, non-byte format, 2-D view, released view, str/None
        with self.assertRaises(BufferError):
            self.codec.verify(memoryview(blob)[::2])
        with self.assertRaises(ValueError):
            self.codec.verify(memoryview(bytearray(16)).cast("I"))
        with self.assertRaises(ValueError):
            self.codec.verify(memoryview(bytearray(16)).cast("B", shape=(4, 4)))
        rel_mv = memoryview(bytearray(blob))
        rel_mv.release()
        with self.assertRaises(ValueError):
            self.codec.verify(rel_mv)
        for bad_buf in ("not-bytes", None, 12345):
            with self.assertRaises(TypeError):
                self.codec.verify(bad_buf)

    # -----------------------------------------------------------------------
    # Python Check 4: Type/overflow/bool-is-int & load_raw_library fail-closed
    # -----------------------------------------------------------------------
    def test_python_type_overflow_bool_and_loader_fail_closed(self) -> None:
        # bool-is-int rejection across all numeric parameters
        with self.assertRaises(TypeError):
            ShadowBranch(True)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            ShadowBranch(Lacuna.INTERIOR, cost=True)
        with self.assertRaises(TypeError):
            ShadowBranch(Lacuna.INTERIOR, flags=False)
        with self.assertRaises(TypeError):
            self.arbiter.select_public([ShadowBranch(Lacuna.INTERIOR)], required_mask=True)
        with self.assertRaises(TypeError):
            self.codec.write(True, 0, [])
        with self.assertRaises(TypeError):
            eval_public_default([True])  # type: ignore[list-item]

        # Negative, overflow, float, None, str rejection
        with self.assertRaises(ValueError):
            ShadowBranch(Lacuna.INTERIOR, cost=-1)
        with self.assertRaises(OverflowError):
            ShadowBranch(Lacuna.INTERIOR, cost=1 << 32)
        with self.assertRaises(OverflowError):
            ShadowBranch(Lacuna.INTERIOR, flags=256)
        with self.assertRaises(TypeError):
            ShadowBranch(Lacuna.INTERIOR, cost=1.5)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            ShadowBranch(Lacuna.INTERIOR, cost=None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            ShadowBranch(Lacuna.INTERIOR, cost="10")  # type: ignore[arg-type]
        with self.assertRaises(OverflowError):
            self.codec.write(
                LMNK_CONTAINER_PROFILE_STATE, 0, [], domain_tag=1 << 64
            )
        with self.assertRaises(ValueError):
            self.arbiter.select_public([ShadowBranch(Lacuna.INTERIOR)] * 5)

        # load_raw_library fail-closed path guards
        with self.assertRaises(ValueError):
            load_raw_library("")
        with self.assertRaises(ValueError):
            load_raw_library("   ")
        with self.assertRaises(ValueError):
            load_raw_library("liminika_ffi.dll")
        with self.assertRaises(ValueError):
            load_raw_library("./libliminika_ffi.so")
        with self.assertRaises(IsADirectoryError):
            load_raw_library(str(Path(__file__).resolve().parent))
        with self.assertRaises(FileNotFoundError):
            load_raw_library(str(Path(__file__).resolve().parent / "missing_lib_xyz.so"))
        with self.assertRaises(TypeError):
            load_raw_library(b"/tmp/lib.so")  # type: ignore[arg-type]

        # LMNK_FFI_LIB & LMNK_ABI_MANIFEST env-var contract (zero legacy alias fallback).
        resolved_lib = _abi.resolve_library_path()
        missing_abs = str(Path(__file__).resolve().parent / "missing_lmnk_ffi_env_xyz.so")
        retired_lib_env = "LIMINIKA" + "_FFI_LIB"
        retired_manifest_env = "LIMINIKA" + "_ABI_MANIFEST"

        # 1. Explicit LMNK_FFI_LIB loads the real shared library cleanly.
        clean_env = {
            k: v
            for k, v in os.environ.items()
            if k not in ("LMNK_FFI_LIB", retired_lib_env, "LMNK_ABI_MANIFEST", retired_manifest_env)
        }
        with mock.patch.dict(os.environ, {**clean_env, "LMNK_FFI_LIB": str(resolved_lib)}, clear=True):
            self.assertEqual(_abi.resolve_library_path(), resolved_lib)
            loaded = load_raw_library()
            self.assertEqual(int(loaded.lmnk_abi_version_hex()), _abi.LMNK_ABI_VERSION_HEX)
            pulse = eval_public_default([Lacuna.INTERIOR, Lacuna.EXTERIOR], locality_sig=0x11223344)
            self.assertEqual(pulse.lacuna, Lacuna.EXTERIOR)

        # 2. Missing, empty, or relative LMNK_FFI_LIB fails closed.
        with mock.patch.dict(os.environ, {**clean_env, "LMNK_FFI_LIB": missing_abs}, clear=True):
            with self.assertRaises(FileNotFoundError):
                _abi.resolve_library_path()
            with self.assertRaises(FileNotFoundError):
                load_raw_library()
        for bad_env_val in ("", "   ", "liminika_ffi.dll", "./libliminika_ffi.so"):
            with mock.patch.dict(os.environ, {**clean_env, "LMNK_FFI_LIB": bad_env_val}, clear=True):
                with self.assertRaises(ValueError):
                    _abi.resolve_library_path()

        # 3. Retired legacy env var alone is strictly ignored (zero compatibility alias).
        with mock.patch.dict(
            os.environ, {**clean_env, retired_lib_env: "relative_retired_alias.so"}, clear=True
        ):
            try:
                fallback_path = _abi.resolve_library_path()
                self.assertEqual(fallback_path.name, _abi._platform_cdylib_filename())
            except FileNotFoundError as exc:
                self.assertNotIn("relative_retired_alias", str(exc))
        with mock.patch.dict(
            os.environ,
            {**clean_env, "LMNK_FFI_LIB": missing_abs, retired_lib_env: str(resolved_lib)},
            clear=True,
        ):
            with self.assertRaises(FileNotFoundError):
                _abi.resolve_library_path()

        # 4. LMNK_ABI_MANIFEST resolves explicitly, rejects blank fail-closed, and ignores legacy name.
        repo_manifest = Path(__file__).resolve().parents[3] / "abi_manifest.json"
        with mock.patch.dict(
            os.environ, {**clean_env, "LMNK_ABI_MANIFEST": str(repo_manifest)}, clear=True
        ):
            self.assertEqual(_manifest_path(), repo_manifest)
        with mock.patch.dict(os.environ, {**clean_env, "LMNK_ABI_MANIFEST": "  "}, clear=True):
            with self.assertRaises(ValueError):
                _manifest_path()
        with mock.patch.dict(
            os.environ, {**clean_env, retired_manifest_env: missing_abs}, clear=True
        ):
            self.assertEqual(_manifest_path(), repo_manifest)

    # -----------------------------------------------------------------------
    # Pillar 6 + Python Check 5: GC storm, 8-thread GIL concurrency, non-ASCII DLL
    # -----------------------------------------------------------------------
    def test_pillar6_gc_storm_8thread_concurrency_and_non_ascii_dll(self) -> None:
        # 1. Background gc.collect() pinning storm
        stop_gc = threading.Event()
        gc_errors: list[BaseException] = []

        def _gc_hammer() -> None:
            try:
                while not stop_gc.is_set():
                    gc.collect()
            except BaseException as exc:
                gc_errors.append(exc)

        gc_thread = threading.Thread(target=_gc_hammer)
        gc_thread.start()
        try:
            for i in range(80):
                ephemeral_a = bytes([(i + k) & 0xFF for k in range(37)])
                ephemeral_b = b"\x00" + ephemeral_a + b"\x00"
                blob = self.codec.write(
                    LMNK_CONTAINER_PROFILE_STATE,
                    LMNK_CONTAINER_FLAG_SNAPSHOT,
                    [
                        (LMNK_SECTION_TRACE_BANK, ephemeral_b),
                        (LMNK_SECTION_KERNEL_STATE, ephemeral_a),
                    ],
                )
                self.assertEqual(self.codec.find_section(blob, LMNK_SECTION_TRACE_BANK).payload, ephemeral_b)
                v = self.arbiter.select_public(
                    [
                        ShadowBranch(Lacuna.INTERIOR, cost=i, branch_tag=100 + i),
                        ShadowBranch(Lacuna.EXTERIOR, cost=0, branch_tag=200 + i),
                    ]
                )
                self.assertEqual(v.selected_branch_tag, 100 + i)
        finally:
            stop_gc.set()
            gc_thread.join()
        self.assertEqual(gc_errors, [])

        # 2. 8-thread concurrent storm vs. single-thread reference
        shared_topo = _build_valid_topology(self.lib)
        shared_tbl = _build_lossless_join_table()
        shared_blob = self.codec.write(
            LMNK_CONTAINER_PROFILE_STATE,
            LMNK_CONTAINER_FLAG_SNAPSHOT,
            [(LMNK_SECTION_KERNEL_STATE, bytes(range(20)))],
        )

        def _worker(iters: int) -> tuple[bytes, int, int, int]:
            pol = _build_valid_policy()
            st = _abi.LmnkKernelState()
            init_rc = self.lib.lmnk_kernel_state_init(8192, 0, byref(st))
            if init_rc != 0:
                raise AssertionError(f"lmnk_kernel_state_init failed: {init_rc}")
            pulse = _abi.LmnkBoundaryPulse()
            dec = _abi.LmnkKernelStepDecision.init()
            last_crc = 0
            last_tag = 0
            err_count = 0
            for i in range(iters):
                par = _build_valid_step_params()
                par.load_sample_q15 = 4096 + (i % 32) * 128
                step_rc = self.lib.lmnk_kernel_step(
                    byref(shared_topo), byref(pol), byref(st), byref(par), byref(pulse), byref(dec)
                )
                if step_rc != 0:
                    raise AssertionError(f"lmnk_kernel_step failed: {step_rc}")
                lac = c_uint8(0xFF)
                eval_rc = self.lib.lmnk_lacuna_table_eval(
                    byref(shared_tbl), i & 0xFF, 0x0F, byref(lac)
                )
                if eval_rc != 0:
                    raise AssertionError(f"lmnk_lacuna_table_eval failed: {eval_rc}")
                v = self.arbiter.select_public(
                    [
                        ShadowBranch(Lacuna.INTERIOR, cost=10 + (i % 16), branch_tag=500 + i),
                        ShadowBranch(Lacuna.EXTERIOR, cost=1, branch_tag=900 + i),
                    ]
                )
                last_tag = v.selected_branch_tag
                try:
                    self.arbiter.select_public(
                        [ShadowBranch(Lacuna.INTERIOR, flags=LMNK_SHADOW_BRANCH_FLAG_CONFINED)]
                    )
                except LmnkConfinementError:
                    err_count += 1
                last_crc = self.codec.verify(shared_blob).header_crc32
            return _raw_bytes(st) + _raw_bytes(pulse), last_tag, last_crc, err_count

        iters = 80
        reference = _worker(iters)
        results: list[tuple[bytes, int, int, int] | None] = [None] * 8
        errors: list[BaseException] = []

        def _runner(slot: int) -> None:
            try:
                results[slot] = _worker(iters)
            except BaseException as exc:
                errors.append(exc)

        threads = [threading.Thread(target=_runner, args=(idx,)) for idx in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(errors, [])
        for slot in range(8):
            self.assertEqual(results[slot], reference)

        # 3. Non-ASCII DLL path in short-lived subprocess (zero Windows handle leak on cleanup)
        resolved_lib = _abi.resolve_library_path()
        py_pkg_root = str(Path(__file__).resolve().parents[1])
        with tempfile.TemporaryDirectory(prefix="lmnk_non_ascii_") as tmp_dir:
            sub_dir = Path(tmp_dir) / "\u30c6\u30b9\u30c8"
            sub_dir.mkdir(parents=True, exist_ok=True)
            copied_lib = sub_dir / resolved_lib.name
            shutil.copyfile(resolved_lib, copied_lib)

            child_code = (
                "import os, sys\n"
                f"sys.path.insert(0, {ascii(py_pkg_root)})\n"
                "from liminika_ffi import Lacuna, ShadowArbiter, ShadowBranch, _abi\n"
                f"target = {ascii(str(copied_lib))}\n"
                "if 'LMNK_FFI_LIB' in os.environ or 'LMNK_ABI_MANIFEST' in os.environ:\n"
                "    raise SystemExit(3)\n"
                "resolved = _abi.resolve_library_path(target)\n"
                "os.environ['LMNK_FFI_LIB'] = target\n"
                "if _abi.resolve_library_path() != resolved:\n"
                "    raise SystemExit(4)\n"
                "arb = ShadowArbiter()\n"
                "v = arb.select_public([ShadowBranch(Lacuna.INTERIOR, cost=5, branch_tag=1234)])\n"
                "if v.selected_branch_tag != 1234 or v.outcome_lacuna != Lacuna.INTERIOR:\n"
                "    raise SystemExit(2)\n"
            )
            env = dict(os.environ)
            env.pop("LMNK_FFI_LIB", None)
            env.pop("LMNK_ABI_MANIFEST", None)
            env.pop("PYTHONOPTIMIZE", None)
            env["PYTHONDONTWRITEBYTECODE"] = "1"
            env["PYTHONUTF8"] = "1"
            proc = subprocess.run(
                [sys.executable, "-B", "-c", child_code],
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=30,
                check=False,
            )
            self.assertEqual(
                proc.returncode,
                0,
                f"Non-ASCII DLL subprocess failed:\nstdout={proc.stdout}\nstderr={proc.stderr}",
            )


if __name__ == "__main__":
    unittest.main()
