// name: ffi/tests/test_c_abi_adversarial.cpp
// SPDX-License-Identifier: MIT OR Apache-2.0

/**
 * @file test_c_abi_adversarial.cpp
 * @brief Six-pillar adversarial C++20 verification suite over the LiminiKa v0.11.0 (`0x00000B00`)
 *        18-export C-ABI (static and shared `cdylib` linkage):
 *        1. Cross-version Prefix-Compat (min-1, exact, +1, +64, +256, +257) & asymmetric handshake
 *        2. 0xA5 sentinel 100% Error Atomicity & 7-stage canonical precedence across all 18 exports
 *        3. Secret confinement, alternating 0-bit NI, & multi-stage TraceBank->KernelStep taint
 *        4. Full-region container 1-bit tamper, size-query TOCTOU, & zero-MiB DoS bounds
 *        5. Counterfactual Lacuna absorption, skip-validate eval, & error-storm recovery
 *        6. 8-thread concurrent storm vs. single-thread reference & 0xCC uninit garbage tolerance
 */

#include <liminika/liminika.h>

#include <algorithm>
#include <array>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

namespace {

constexpr uint8_t kSentinel = 0xA5U;
constexpr size_t kMaxSlack = 256U;

void require(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL at %s:%d: %s\n", __FILE__, line, expr);
        std::exit(1);
    }
}

#define LMNK_CHECK(expr) require((expr), #expr, __LINE__)

template <typename T>
struct ExtendedPod {
    alignas(8) T base;
    uint8_t tail[kMaxSlack + 8U];
};

template <typename T>
void fill_sentinel_pod(T& obj) {
    std::memset(&obj, kSentinel, sizeof(T));
}

template <typename T>
bool bytes_equal(const T& a, const T& b) {
    return std::memcmp(&a, &b, sizeof(T)) == 0;
}

bool all_bytes_equal(const uint8_t* ptr, size_t len, uint8_t expected) {
    for (size_t i = 0U; i < len; ++i) {
        if (ptr[i] != expected) {
            return false;
        }
    }
    return true;
}

lmnk_lacuna_rule_table_t build_lossless_join_table() {
    lmnk_lacuna_rule_table_t tbl{};
    for (uint32_t s = 0U; s < 256U; ++s) {
        const uint32_t l0 = s & 0x03U;
        const uint32_t l1 = (s >> 2U) & 0x03U;
        const uint32_t l2 = (s >> 4U) & 0x03U;
        const uint32_t l3 = (s >> 6U) & 0x03U;
        const uint32_t m01 = l0 >= l1 ? l0 : l1;
        const uint32_t m23 = l2 >= l3 ? l2 : l3;
        const uint32_t m = m01 >= m23 ? m01 : m23;
        tbl.packed[s >> 2U] |= static_cast<uint8_t>((m & 0x03U) << ((s & 0x03U) << 1U));
    }
    return tbl;
}

lmnk_space_topology_t build_valid_topology() {
    lmnk_space_topology_t topo{};
    topo.flags = LMNK_TOPOLOGY_FLAG_ALLOW_BYPASS;
    topo.port_count = 3U;
    topo.ports[0] = {static_cast<uint8_t>(LMNK_POLICY_TAG_PINNED_GUARD),
                     static_cast<uint8_t>(LMNK_RESTRICT_PINNED),
                     static_cast<uint8_t>(LMNK_PORT_ROLE_ANCHOR), 0U};
    topo.ports[1] = {0U, 0U, 0U, 0U};
    topo.ports[2] = {static_cast<uint8_t>(LMNK_POLICY_TAG_EGRESS_SINK), 0U, 0U, 0U};
    topo.lane_count = 2U;
    topo.lanes[0] = {
        0x0003U, 0x0001U, 95U, static_cast<uint8_t>(LMNK_LANE_FLAG_BYPASS_OK), {0U, 0U}};
    topo.lanes[1] = {
        0x0007U, 0x0001U, 80U, static_cast<uint8_t>(LMNK_LANE_FLAG_EGRESS_PATH), {0U, 0U}};
    topo.tag_clauses[0] = {static_cast<uint8_t>(LMNK_POLICY_TAG_TAINTED_EGRESS_TRIAD),
                           static_cast<uint8_t>(LMNK_POLICY_TAG_TAINTED_EGRESS_TRIAD)};
    LMNK_CHECK(lmnk_topology_finalize(&topo) == LMNK_OK);
    return topo;
}

lmnk_kernel_policy_t build_valid_policy() {
    lmnk_kernel_policy_t pol = lmnk_kernel_policy_init();
    pol.bound_spec = {24576U, 2048U, 3U, 8U, 32U, 0U};
    pol.residual = {static_cast<uint8_t>(LMNK_KERNEL_MODE_STRICT), 2U, 16U, 0U};
    pol.contact_lens.channel_mask = static_cast<uint16_t>(LMNK_FULL_CHANNEL_MASK);
    pol.junction_policy.tag_clauses[0] = {
        static_cast<uint8_t>(LMNK_POLICY_TAG_TAINTED_EGRESS_TRIAD),
        static_cast<uint8_t>(LMNK_POLICY_TAG_TAINTED_EGRESS_TRIAD)};
    pol.step_budget_limit = 4U;
    return pol;
}

lmnk_kernel_step_params_t build_valid_step_params() {
    lmnk_kernel_step_params_t par = lmnk_kernel_step_params_init();
    par.scope = {0x0001U, 0x0001U, 0x0002U, 0U};
    par.load_sample_q15 = 8192U;
    par.observations[0].lacuna_code = static_cast<uint8_t>(LMNK_LACUNA_INTERIOR);
    par.observations[0].confidence_q7 = 100U;
    return par;
}

lmnk_shadow_select_params_t build_valid_shadow_params(uint8_t zone_mode) {
    lmnk_shadow_select_params_t p = lmnk_shadow_select_params_init();
    p.zone_mode = zone_mode;
    p.active_mask = 0x03U;
    p.branches[0] = {static_cast<uint8_t>(LMNK_LACUNA_INTERIOR), 0U, 0U, 40U, 101U, 0U};
    p.branches[1] = {static_cast<uint8_t>(LMNK_LACUNA_EXTERIOR), 0U, 0U, 10U, 202U, 0U};
    return p;
}

lmnk_bound_bank_observe_params_t build_valid_bound_init_params() {
    lmnk_bound_bank_observe_params_t bp = lmnk_bound_bank_observe_params_init();
    bp.op = LMNK_BOUND_OP_INIT;
    bp.axis_count = 2U;
    bp.specs[0] = {24000U, 2000U, 2U, 16U, 40U, 0U};
    bp.specs[1] = {20000U, 1000U, 2U, 16U, 40U, 0U};
    bp.samples_q15[0] = 8000U;
    bp.samples_q15[1] = 8000U;
    return bp;
}

std::vector<uint8_t> build_three_section_container() {
    static constexpr uint8_t kSec1[20] = {1,  2,  3,  4,  5,  6,  7,  8,  9,  10,
                                          11, 12, 13, 14, 15, 16, 17, 18, 19, 20};
    static constexpr uint8_t kSec2[24] = {0x10, 0x00, 0x20, 0x30, 0x40, 0x50, 0x60, 0x70,
                                          0x80, 0x90, 0xA0, 0xB0, 0xC0, 0xD0, 0xE0, 0xF0,
                                          0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08};
    static constexpr uint8_t kSec3[32] = {0xAA, 0xBB, 0xCC, 0xDD, 0x00, 0x11, 0x22, 0x33,
                                          0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xEE, 0xFF,
                                          1,    2,    3,    4,    5,    6,    7,    8,
                                          9,    10,   11,   12,   13,   14,   15,   16};

    lmnk_section_input_t secs[3]{};
    secs[0] = {kSec2, sizeof(kSec2), static_cast<uint16_t>(LMNK_SECTION_TRACE_BANK), 0U, 0U};
    secs[1] = {kSec1, sizeof(kSec1), static_cast<uint16_t>(LMNK_SECTION_KERNEL_STATE), 0U, 0U};
    secs[2] = {kSec3, sizeof(kSec3), static_cast<uint16_t>(LMNK_SECTION_CONTENT_HASH), 0U, 0U};

    lmnk_container_write_params_t wp = lmnk_container_write_params_init();
    wp.container_flags = LMNK_CONTAINER_FLAG_SNAPSHOT;
    wp.topology_crc32 = 0x55AA1234U;
    wp.profile_kind = static_cast<uint16_t>(LMNK_CONTAINER_PROFILE_STATE);
    wp.format_minor = 0U;
    wp.domain_tag = 0ULL;

    size_t req = 0U;
    LMNK_CHECK(lmnk_container_write(&wp, secs, 3U, nullptr, 0U, &req) == LMNK_OK);
    LMNK_CHECK(req == 320U);

    std::vector<uint8_t> out(req, 0U);
    size_t written = 0U;
    LMNK_CHECK(lmnk_container_write(&wp, secs, 3U, out.data(), out.size(), &written) == LMNK_OK);
    LMNK_CHECK(written == req);
    return out;
}

template <typename InT, typename Fn>
void verify_input_prefix_compat(const InT& valid_in, Fn&& invoke_with_sentinel_check) {
    // 1. min_prefix_size - 1 -> LMNK_ERR_STRUCT_SIZE (-4)
    {
        ExtendedPod<InT> ext{};
        ext.base = valid_in;
        ext.base.struct_size = static_cast<uint32_t>(sizeof(InT) - 1U);
        LMNK_CHECK(invoke_with_sentinel_check(&ext.base, true) == LMNK_ERR_STRUCT_SIZE);
    }
    // 2. exact size -> LMNK_OK
    {
        ExtendedPod<InT> ext{};
        ext.base = valid_in;
        ext.base.struct_size = static_cast<uint32_t>(sizeof(InT));
        LMNK_CHECK(invoke_with_sentinel_check(&ext.base, false) == LMNK_OK);
    }
    // 3. min + 1 (non-8-multiple Case B): zero tail OK, non-zero tail -> -1
    {
        ExtendedPod<InT> ext{};
        ext.base = valid_in;
        ext.base.struct_size = static_cast<uint32_t>(sizeof(InT) + 1U);
        LMNK_CHECK(invoke_with_sentinel_check(&ext.base, false) == LMNK_OK);
        ext.tail[0] = 0x01U;
        LMNK_CHECK(invoke_with_sentinel_check(&ext.base, true) == LMNK_ERR_INVALID_ARGUMENT);
    }
    // 4. current + 64 B zero tail -> LMNK_OK
    {
        ExtendedPod<InT> ext{};
        ext.base = valid_in;
        ext.base.struct_size = static_cast<uint32_t>(sizeof(InT) + 64U);
        LMNK_CHECK(invoke_with_sentinel_check(&ext.base, false) == LMNK_OK);
    }
    // 5. current + 256 B: zero tail OK, last byte non-zero -> -1
    {
        ExtendedPod<InT> ext{};
        ext.base = valid_in;
        ext.base.struct_size = static_cast<uint32_t>(sizeof(InT) + kMaxSlack);
        LMNK_CHECK(invoke_with_sentinel_check(&ext.base, false) == LMNK_OK);
        ext.tail[kMaxSlack - 1U] = 0x80U;
        LMNK_CHECK(invoke_with_sentinel_check(&ext.base, true) == LMNK_ERR_INVALID_ARGUMENT);
    }
    // 6. current + 257 B -> LMNK_ERR_STRUCT_SIZE (-4)
    {
        ExtendedPod<InT> ext{};
        ext.base = valid_in;
        ext.base.struct_size = static_cast<uint32_t>(sizeof(InT) + kMaxSlack + 1U);
        LMNK_CHECK(invoke_with_sentinel_check(&ext.base, true) == LMNK_ERR_STRUCT_SIZE);
    }
}

template <typename OutT, typename Fn>
void verify_output_prefix_compat(Fn&& invoke_out) {
    // 1. min - 1 -> -4, full sentinel untouched
    {
        ExtendedPod<OutT> ext;
        fill_sentinel_pod(ext);
        ext.base.struct_size = static_cast<uint32_t>(sizeof(OutT) - 1U);
        const ExtendedPod<OutT> before = ext;
        LMNK_CHECK(invoke_out(&ext.base) == LMNK_ERR_STRUCT_SIZE);
        LMNK_CHECK(bytes_equal(ext, before));
    }
    // 2. exact, +1, +64, +256 -> LMNK_OK, struct_size stamped, tail zeroed, guard beyond untouched
    const size_t slacks[4] = {0U, 1U, 64U, kMaxSlack};
    for (size_t slack : slacks) {
        ExtendedPod<OutT> ext;
        fill_sentinel_pod(ext);
        ext.base.struct_size = static_cast<uint32_t>(sizeof(OutT) + slack);
        LMNK_CHECK(invoke_out(&ext.base) == LMNK_OK);
        LMNK_CHECK(ext.base.struct_size == sizeof(OutT));
        LMNK_CHECK(all_bytes_equal(ext.tail, slack, 0U));
        LMNK_CHECK(all_bytes_equal(ext.tail + slack, sizeof(ext.tail) - slack, kSentinel));
    }
    // 3. current + 257 -> -4, full sentinel untouched
    {
        ExtendedPod<OutT> ext;
        fill_sentinel_pod(ext);
        ext.base.struct_size = static_cast<uint32_t>(sizeof(OutT) + kMaxSlack + 1U);
        const ExtendedPod<OutT> before = ext;
        LMNK_CHECK(invoke_out(&ext.base) == LMNK_ERR_STRUCT_SIZE);
        LMNK_CHECK(bytes_equal(ext, before));
    }
}

// ===========================================================================
// Pillar 1: Cross-Version Prefix-Compat & Asymmetric Handshake
// ===========================================================================
void test_pillar1_prefix_compat_and_handshake() {
    // Asymmetric SemVer handshake checks.
    LMNK_CHECK(LMNK_ABI_IS_COMPATIBLE(0x00000B00U, 0x00000B00U) != 0);
    LMNK_CHECK(LMNK_ABI_IS_COMPATIBLE(0x00000B00U, 0x00000B99U) != 0);
    LMNK_CHECK(LMNK_ABI_IS_COMPATIBLE(0x00000B00U, 0x00000A00U) == 0);
    LMNK_CHECK(LMNK_ABI_IS_COMPATIBLE(0x00000B00U, 0x00000C00U) == 0);
    LMNK_CHECK(LMNK_ABI_IS_COMPATIBLE(0x00010100U, 0x00010000U) != 0);
    LMNK_CHECK(LMNK_ABI_IS_COMPATIBLE(0x00010000U, 0x00010100U) == 0);
    LMNK_CHECK(LMNK_ABI_IS_COMPATIBLE(0x00020000U, 0x00010000U) == 0);
    LMNK_CHECK(LMNK_ABI_IS_COMPATIBLE(0x00010000U, 0x00020000U) == 0);

    const lmnk_space_topology_t topo = build_valid_topology();
    const lmnk_kernel_policy_t pol = build_valid_policy();
    const lmnk_kernel_step_params_t spar = build_valid_step_params();
    const std::vector<uint8_t> container = build_three_section_container();

    // Output versioned POD 1: lmnk_abi_info_t
    verify_output_prefix_compat<lmnk_abi_info_t>(
        [](lmnk_abi_info_t* out) { return lmnk_abi_info(out); });

    // Input versioned POD 2: lmnk_kernel_policy_t
    verify_input_prefix_compat<lmnk_kernel_policy_t>(
        pol, [&](const lmnk_kernel_policy_t* p, bool expect_err) {
            lmnk_kernel_state_t st{};
            LMNK_CHECK(lmnk_kernel_state_init(8192U, 0U, &st) == LMNK_OK);
            const lmnk_kernel_state_t st_before = st;
            lmnk_boundary_pulse_t pulse;
            fill_sentinel_pod(pulse);
            const lmnk_boundary_pulse_t p_before = pulse;
            lmnk_kernel_step_decision_t dec = lmnk_kernel_step_decision_init();
            const lmnk_status_t rc = lmnk_kernel_step(&topo, p, &st, &spar, &pulse, &dec);
            if (expect_err) {
                LMNK_CHECK(bytes_equal(st, st_before));
                LMNK_CHECK(bytes_equal(pulse, p_before));
            }
            return rc;
        });

    // Input versioned POD 3: lmnk_kernel_step_params_t
    verify_input_prefix_compat<lmnk_kernel_step_params_t>(
        spar, [&](const lmnk_kernel_step_params_t* p, bool expect_err) {
            lmnk_kernel_state_t st{};
            LMNK_CHECK(lmnk_kernel_state_init(8192U, 0U, &st) == LMNK_OK);
            const lmnk_kernel_state_t st_before = st;
            lmnk_boundary_pulse_t pulse;
            fill_sentinel_pod(pulse);
            const lmnk_boundary_pulse_t p_before = pulse;
            const lmnk_status_t rc = lmnk_kernel_step(&topo, &pol, &st, p, &pulse, nullptr);
            if (expect_err) {
                LMNK_CHECK(bytes_equal(st, st_before));
                LMNK_CHECK(bytes_equal(pulse, p_before));
            }
            return rc;
        });

    // Output versioned POD 4: lmnk_kernel_step_decision_t
    verify_output_prefix_compat<lmnk_kernel_step_decision_t>([&](lmnk_kernel_step_decision_t* d) {
        lmnk_kernel_state_t st{};
        LMNK_CHECK(lmnk_kernel_state_init(8192U, 0U, &st) == LMNK_OK);
        lmnk_boundary_pulse_t pulse{};
        return lmnk_kernel_step(&topo, &pol, &st, &spar, &pulse, d);
    });

    // Input versioned POD 5: lmnk_public_eval_params_t
    lmnk_public_eval_params_t pub = lmnk_public_eval_params_init();
    pub.raw_lanes4 = LMNK_PACK_LANES4(LMNK_LACUNA_INTERIOR, 0U, 0U, 0U);
    pub.active_mask = 0x01U;
    pub.confidence_q7 = 100U;
    verify_input_prefix_compat<lmnk_public_eval_params_t>(
        pub, [&](const lmnk_public_eval_params_t* p, bool expect_err) {
            lmnk_boundary_pulse_t pulse;
            fill_sentinel_pod(pulse);
            const lmnk_boundary_pulse_t before = pulse;
            const lmnk_status_t rc = lmnk_eval_public_default(p, &pulse);
            if (expect_err) {
                LMNK_CHECK(bytes_equal(pulse, before));
            }
            return rc;
        });

    // Input & Output versioned PODs 6 & 7: trace_bank_step_{params,result}
    lmnk_trace_bank_step_params_t tp = lmnk_trace_bank_step_params_init();
    tp.op = LMNK_TRACE_OP_INIT;
    verify_input_prefix_compat<lmnk_trace_bank_step_params_t>(
        tp, [&](const lmnk_trace_bank_step_params_t* p, bool expect_err) {
            lmnk_trace_bank_t bank;
            fill_sentinel_pod(bank);
            const lmnk_trace_bank_t b_before = bank;
            lmnk_trace_bank_step_result_t res;
            fill_sentinel_pod(res);
            res.struct_size = static_cast<uint32_t>(sizeof(res));
            const lmnk_trace_bank_step_result_t r_before = res;
            const lmnk_status_t rc = lmnk_trace_bank_step(&bank, p, &res);
            if (expect_err) {
                LMNK_CHECK(bytes_equal(bank, b_before));
                LMNK_CHECK(bytes_equal(res, r_before));
            }
            return rc;
        });
    verify_output_prefix_compat<lmnk_trace_bank_step_result_t>(
        [&](lmnk_trace_bank_step_result_t* r) {
            lmnk_trace_bank_t bank{};
            return lmnk_trace_bank_step(&bank, &tp, r);
        });

    // Input versioned POD 8: lmnk_bound_bank_observe_params_t
    const lmnk_bound_bank_observe_params_t bp = build_valid_bound_init_params();
    verify_input_prefix_compat<lmnk_bound_bank_observe_params_t>(
        bp, [&](const lmnk_bound_bank_observe_params_t* p, bool expect_err) {
            lmnk_bound_bank_t bank;
            fill_sentinel_pod(bank);
            const lmnk_bound_bank_t b_before = bank;
            lmnk_bound_summary_t sum;
            fill_sentinel_pod(sum);
            const lmnk_bound_summary_t s_before = sum;
            const lmnk_status_t rc = lmnk_bound_bank_observe(&bank, p, &sum);
            if (expect_err) {
                LMNK_CHECK(bytes_equal(bank, b_before));
                LMNK_CHECK(bytes_equal(sum, s_before));
            }
            return rc;
        });

    // Input versioned POD 9: lmnk_container_write_params_t
    lmnk_container_write_params_t wp = lmnk_container_write_params_init();
    wp.profile_kind = static_cast<uint16_t>(LMNK_CONTAINER_PROFILE_STATE);
    wp.container_flags = LMNK_CONTAINER_FLAG_SNAPSHOT;
    verify_input_prefix_compat<lmnk_container_write_params_t>(
        wp, [&](const lmnk_container_write_params_t* p, bool expect_err) {
            size_t written = 0xA5A5A5A5U;
            const size_t before = written;
            const lmnk_status_t rc = lmnk_container_write(p, nullptr, 0U, nullptr, 0U, &written);
            if (expect_err) {
                LMNK_CHECK(written == before);
            }
            return rc;
        });

    // Output versioned POD 10 & 11: container_verify_report & container_section_view
    verify_output_prefix_compat<lmnk_container_verify_report_t>(
        [&](lmnk_container_verify_report_t* r) {
            return lmnk_container_verify(container.data(), container.size(), r);
        });
    verify_output_prefix_compat<lmnk_container_section_view_t>(
        [&](lmnk_container_section_view_t* v) {
            return lmnk_container_find_section(container.data(), container.size(),
                                               static_cast<uint16_t>(LMNK_SECTION_CONTENT_HASH), v);
        });

    // Input & Output versioned PODs 12 & 13: shadow_select_params & shadow_verdict
    const lmnk_shadow_select_params_t sp =
        build_valid_shadow_params(static_cast<uint8_t>(LMNK_SHADOW_ZONE_PUBLIC_ONLY));
    verify_input_prefix_compat<lmnk_shadow_select_params_t>(
        sp, [&](const lmnk_shadow_select_params_t* p, bool expect_err) {
            lmnk_shadow_verdict_t v;
            fill_sentinel_pod(v);
            v.struct_size = static_cast<uint32_t>(sizeof(v));
            const lmnk_shadow_verdict_t before = v;
            const lmnk_status_t rc = lmnk_shadow_select_best(p, &v);
            if (expect_err) {
                LMNK_CHECK(bytes_equal(v, before));
            }
            return rc;
        });
    verify_output_prefix_compat<lmnk_shadow_verdict_t>(
        [&](lmnk_shadow_verdict_t* v) { return lmnk_shadow_select_best(&sp, v); });
}

// ===========================================================================
// Pillar 2: 0xA5 Sentinel Error Atomicity & 7-Stage Canonical Precedence
// ===========================================================================
void test_pillar2_error_atomicity_and_precedence() {
    std::array<bool, 18> tested{};

    // 1..3: Handshake & diagnostic functions + unknown status strings
    LMNK_CHECK(lmnk_abi_version_hex() == LMNK_ABI_VERSION_HEX);
    tested[0] = true;
    LMNK_CHECK(std::strcmp(lmnk_abi_version_string(), LMNK_ABI_VERSION_STRING) == 0);
    tested[1] = true;
    LMNK_CHECK(std::strcmp(lmnk_status_to_string(LMNK_ERR_PANIC_CAUGHT), "LMNK_ERR_PANIC_CAUGHT") ==
               0);
    const lmnk_status_t unknown_codes[6] = {INT32_MIN, -999, -8, -31, 1, INT32_MAX};
    for (lmnk_status_t code : unknown_codes) {
        LMNK_CHECK(std::strcmp(lmnk_status_to_string(code), "LMNK_ERR_UNKNOWN") == 0);
    }
    tested[2] = true;

    // 4: lmnk_abi_info: Stage 1 NULL (-2) > Stage 2 align (+1/+2/+4 -> -3) > Stage 3 size (-4)
    {
        LMNK_CHECK(lmnk_abi_info(nullptr) == LMNK_ERR_NULL_POINTER);
        alignas(16) uint8_t raw[128];
        std::memset(raw, kSentinel, sizeof(raw));
        const size_t offsets[3] = {1U, 2U, 4U};
        for (size_t off : offsets) {
            uint32_t bad_sz = 0U;
            std::memcpy(raw + off, &bad_sz, sizeof(bad_sz));
            uint8_t before[128];
            std::memcpy(before, raw, sizeof(raw));
            auto* mis = static_cast<lmnk_abi_info_t*>(static_cast<void*>(raw + off));
            LMNK_CHECK(lmnk_abi_info(mis) == LMNK_ERR_ALIGNMENT);
            LMNK_CHECK(std::memcmp(raw, before, sizeof(raw)) == 0);
        }
        tested[3] = true;
    }

    // 5..6: lmnk_topology_validate & lmnk_topology_finalize
    {
        LMNK_CHECK(lmnk_topology_validate(nullptr) == LMNK_ERR_NULL_POINTER);
        LMNK_CHECK(lmnk_topology_finalize(nullptr) == LMNK_ERR_NULL_POINTER);
        alignas(16) uint8_t raw[256];
        std::memset(raw, kSentinel, sizeof(raw));
        uint8_t before[256];
        std::memcpy(before, raw, sizeof(raw));
        auto* mis_c = static_cast<const lmnk_space_topology_t*>(static_cast<const void*>(raw + 1U));
        auto* mis_m = static_cast<lmnk_space_topology_t*>(static_cast<void*>(raw + 1U));
        LMNK_CHECK(lmnk_topology_validate(mis_c) == LMNK_ERR_ALIGNMENT);
        LMNK_CHECK(lmnk_topology_finalize(mis_m) == LMNK_ERR_ALIGNMENT);
        LMNK_CHECK(std::memcmp(raw, before, sizeof(raw)) == 0);
        tested[4] = true;
        tested[5] = true;
    }

    // 7: lmnk_kernel_state_init: NULL (-2) > align (+1/+2 -> -3) > invalid arg (-1)
    {
        LMNK_CHECK(lmnk_kernel_state_init(65535U, 255U, nullptr) == LMNK_ERR_NULL_POINTER);
        alignas(16) uint8_t raw[64];
        std::memset(raw, kSentinel, sizeof(raw));
        for (size_t off : {size_t{1}, size_t{2}}) {
            uint8_t before[64];
            std::memcpy(before, raw, sizeof(raw));
            auto* mis = static_cast<lmnk_kernel_state_t*>(static_cast<void*>(raw + off));
            LMNK_CHECK(lmnk_kernel_state_init(65535U, 255U, mis) == LMNK_ERR_ALIGNMENT);
            LMNK_CHECK(std::memcmp(raw, before, sizeof(raw)) == 0);
        }
        lmnk_kernel_state_t st;
        fill_sentinel_pod(st);
        const lmnk_kernel_state_t before = st;
        LMNK_CHECK(lmnk_kernel_state_init(32769U, 0U, &st) == LMNK_ERR_INVALID_ARGUMENT);
        LMNK_CHECK(bytes_equal(st, before));
        tested[6] = true;
    }

    const lmnk_space_topology_t topo = build_valid_topology();
    const lmnk_kernel_policy_t pol = build_valid_policy();
    const lmnk_kernel_step_params_t spar = build_valid_step_params();

    // 8: lmnk_kernel_step: full 7-stage precedence + overlap + policy(-14) > topo(-11) > state(-10)
    {
        lmnk_kernel_state_t st{};
        LMNK_CHECK(lmnk_kernel_state_init(8192U, 0U, &st) == LMNK_OK);
        lmnk_boundary_pulse_t pulse;
        fill_sentinel_pod(pulse);
        lmnk_kernel_step_decision_t dec;
        fill_sentinel_pod(dec);
        dec.struct_size = static_cast<uint32_t>(sizeof(dec));

        // Stage 1 NULL beats Stage 3 bad struct_size
        lmnk_kernel_policy_t bad_sz_pol = pol;
        bad_sz_pol.struct_size = 0U;
        const lmnk_boundary_pulse_t p_before = pulse;
        LMNK_CHECK(lmnk_kernel_step(nullptr, &bad_sz_pol, &st, &spar, &pulse, &dec) ==
                   LMNK_ERR_NULL_POINTER);
        LMNK_CHECK(bytes_equal(pulse, p_before));

        // Stage 4 overlap (policy overlaps decision) beats Stage 5 bad reserved
        alignas(16) uint8_t shared[128];
        std::memset(shared, kSentinel, sizeof(shared));
        lmnk_kernel_policy_t bad_res_pol = pol;
        bad_res_pol.reserved[0] = 1U;
        std::memcpy(shared, &bad_res_pol, sizeof(bad_res_pol));
        auto* p_alias = static_cast<const lmnk_kernel_policy_t*>(static_cast<const void*>(shared));
        auto* d_alias = static_cast<lmnk_kernel_step_decision_t*>(static_cast<void*>(shared));
        uint8_t shared_before[128];
        std::memcpy(shared_before, shared, sizeof(shared));
        LMNK_CHECK(lmnk_kernel_step(&topo, p_alias, &st, &spar, &pulse, d_alias) ==
                   LMNK_ERR_POINTER_OVERLAP);
        LMNK_CHECK(std::memcmp(shared, shared_before, sizeof(shared)) == 0);

        // Stage 6: Policy (-14) > Topo (-11) > State (-10)
        lmnk_kernel_policy_t bad_pol = pol;
        bad_pol.bound_spec.ema_shift = 0U;
        lmnk_space_topology_t bad_topo = topo;
        bad_topo.port_count = 0U;
        lmnk_kernel_state_t bad_st = st;
        bad_st.reserved[0] = 0xFFU;
        const lmnk_kernel_state_t bad_st_before = bad_st;
        LMNK_CHECK(lmnk_kernel_step(&bad_topo, &bad_pol, &bad_st, &spar, &pulse, &dec) ==
                   LMNK_ERR_POLICY_INVALID);
        LMNK_CHECK(lmnk_kernel_step(&bad_topo, &pol, &bad_st, &spar, &pulse, &dec) ==
                   LMNK_ERR_TOPOLOGY_INVALID);
        LMNK_CHECK(lmnk_kernel_step(&topo, &pol, &bad_st, &spar, &pulse, &dec) ==
                   LMNK_ERR_INVALID_STATE);
        LMNK_CHECK(bytes_equal(bad_st, bad_st_before));
        LMNK_CHECK(bytes_equal(pulse, p_before));
        tested[7] = true;
    }

    // 9: lmnk_eval_public_default: NULL > align > size > overlap > reserved > confinement
    {
        lmnk_public_eval_params_t pub = lmnk_public_eval_params_init();
        pub.policy_tag = static_cast<uint8_t>(LMNK_POLICY_TAG_SECRET);
        pub.reserved[0] = 1U;
        lmnk_boundary_pulse_t pulse;
        fill_sentinel_pod(pulse);
        const lmnk_boundary_pulse_t before = pulse;
        // Stage 5 reserved (-1) precedes Stage 7 confinement (-30)
        LMNK_CHECK(lmnk_eval_public_default(&pub, &pulse) == LMNK_ERR_INVALID_ARGUMENT);
        LMNK_CHECK(bytes_equal(pulse, before));
        pub.reserved[0] = 0U;
        LMNK_CHECK(lmnk_eval_public_default(&pub, &pulse) == LMNK_ERR_LOCAL_CONTAMINATION);
        LMNK_CHECK(bytes_equal(pulse, before));
        tested[8] = true;
    }

    // 10..12: lacuna_table_{validate,eval,apply_reject}
    {
        const lmnk_lacuna_rule_table_t tbl = build_lossless_join_table();
        LMNK_CHECK(lmnk_lacuna_table_validate(nullptr) == LMNK_ERR_NULL_POINTER);
        tested[9] = true;

        uint8_t out = kSentinel;
        LMNK_CHECK(lmnk_lacuna_table_eval(&tbl, 0U, 0xFFU, nullptr) == LMNK_ERR_NULL_POINTER);
        // Overlap table & out
        lmnk_lacuna_rule_table_t tbl_mut = tbl;
        const lmnk_lacuna_rule_table_t tbl_before = tbl_mut;
        LMNK_CHECK(lmnk_lacuna_table_eval(&tbl_mut, 0U, 0xFFU, &tbl_mut.packed[0]) ==
                   LMNK_ERR_POINTER_OVERLAP);
        LMNK_CHECK(bytes_equal(tbl_mut, tbl_before));
        LMNK_CHECK(lmnk_lacuna_table_eval(&tbl, 0U, 0x10U, &out) == LMNK_ERR_INVALID_ARGUMENT);
        LMNK_CHECK(out == kSentinel);
        tested[10] = true;

        lmnk_reject_filter_t bad_filt{};
        bad_filt.packed[0] = 0x03U;
        lmnk_lacuna_rule_table_t bad_base{};
        bad_base.packed[0] = 0xFFU;
        lmnk_lacuna_rule_table_t out_tbl;
        fill_sentinel_pod(out_tbl);
        const lmnk_lacuna_rule_table_t out_before = out_tbl;
        // Stage 1 NULL beats Stage 4 overlap
        LMNK_CHECK(lmnk_lacuna_table_apply_reject(&tbl_mut, nullptr, &tbl_mut) ==
                   LMNK_ERR_NULL_POINTER);
        // Stage 5 invalid filter (-1) beats Stage 6 invalid base (-10)
        LMNK_CHECK(lmnk_lacuna_table_apply_reject(&bad_base, &bad_filt, &out_tbl) ==
                   LMNK_ERR_INVALID_ARGUMENT);
        LMNK_CHECK(bytes_equal(out_tbl, out_before));
        tested[11] = true;
    }

    // 13: lmnk_shadow_select_best: Stage 1..7 + Policy (-14) vs Zone (-30)
    {
        lmnk_shadow_select_params_t sp =
            build_valid_shadow_params(static_cast<uint8_t>(LMNK_SHADOW_ZONE_PUBLIC_ONLY));
        sp.branches[0].flags =
            static_cast<uint8_t>(LMNK_SHADOW_BRANCH_FLAG_VETOED | LMNK_SHADOW_BRANCH_FLAG_MASKED |
                                 LMNK_SHADOW_BRANCH_FLAG_CONFINED);
        lmnk_shadow_verdict_t v;
        fill_sentinel_pod(v);
        v.struct_size = static_cast<uint32_t>(sizeof(v));
        const lmnk_shadow_verdict_t v_before = v;
        // Policy (-14) precedes Zone (-30)
        LMNK_CHECK(lmnk_shadow_select_best(&sp, &v) == LMNK_ERR_POLICY_INVALID);
        LMNK_CHECK(bytes_equal(v, v_before));
        // Overlap (-7) precedes reserved (-1)
        alignas(16) uint8_t shared[96];
        std::memset(shared, kSentinel, sizeof(shared));
        sp.reserved_tail = 1ULL;
        std::memcpy(shared, &sp, sizeof(sp));
        auto* p_alias =
            static_cast<const lmnk_shadow_select_params_t*>(static_cast<const void*>(shared));
        auto* v_alias = static_cast<lmnk_shadow_verdict_t*>(static_cast<void*>(shared));
        uint32_t vsz = static_cast<uint32_t>(sizeof(lmnk_shadow_verdict_t));
        // Overlap at +48 so params[0..80) and verdict[48..72) have distinct struct_size heads!
        std::memcpy(shared + 48U, &vsz, sizeof(vsz));
        v_alias = static_cast<lmnk_shadow_verdict_t*>(static_cast<void*>(shared + 48U));
        uint8_t shared_before[96];
        std::memcpy(shared_before, shared, sizeof(shared));
        LMNK_CHECK(lmnk_shadow_select_best(p_alias, v_alias) == LMNK_ERR_POINTER_OVERLAP);
        LMNK_CHECK(std::memcmp(shared, shared_before, sizeof(shared)) == 0);
        tested[12] = true;
    }

    // 14..15: lmnk_trace_bank_step & lmnk_bound_bank_observe
    {
        lmnk_trace_bank_t tb;
        fill_sentinel_pod(tb);
        const lmnk_trace_bank_t tb_before = tb;
        lmnk_trace_bank_step_params_t tp = lmnk_trace_bank_step_params_init();
        tp.op = 99U;
        lmnk_trace_bank_step_result_t tr;
        fill_sentinel_pod(tr);
        tr.struct_size = static_cast<uint32_t>(sizeof(tr));
        const lmnk_trace_bank_step_result_t tr_before = tr;
        LMNK_CHECK(lmnk_trace_bank_step(&tb, &tp, &tr) == LMNK_ERR_INVALID_ARGUMENT);
        LMNK_CHECK(bytes_equal(tb, tb_before));
        LMNK_CHECK(bytes_equal(tr, tr_before));
        tested[13] = true;

        lmnk_bound_bank_t bb;
        fill_sentinel_pod(bb);
        const lmnk_bound_bank_t bb_before = bb;
        lmnk_bound_bank_observe_params_t bp = build_valid_bound_init_params();
        bp.specs[0].ema_shift = 0U;
        lmnk_bound_summary_t sum;
        fill_sentinel_pod(sum);
        const lmnk_bound_summary_t sum_before = sum;
        LMNK_CHECK(lmnk_bound_bank_observe(&bb, &bp, &sum) == LMNK_ERR_POLICY_INVALID);
        LMNK_CHECK(bytes_equal(bb, bb_before));
        LMNK_CHECK(bytes_equal(sum, sum_before));
        tested[14] = true;
    }

    // 16: lmnk_container_write: all 8 overlap geometries + legal shared read-only payload
    {
        alignas(16) uint8_t arena[512];
        std::memset(arena, kSentinel, sizeof(arena));
        const uint8_t payload_a[16] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
        lmnk_container_write_params_t wp = lmnk_container_write_params_init();
        wp.profile_kind = static_cast<uint16_t>(LMNK_CONTAINER_PROFILE_STATE);
        wp.container_flags = LMNK_CONTAINER_FLAG_SNAPSHOT;
        lmnk_section_input_t sec = {payload_a, sizeof(payload_a),
                                    static_cast<uint16_t>(LMNK_SECTION_KERNEL_STATE), 0U, 0U};

        // Overlap 1: buf_out overlaps written_out
        auto* out_p = arena;
        auto* wr_p = static_cast<size_t*>(static_cast<void*>(arena + 8U));
        LMNK_CHECK(lmnk_container_write(&wp, &sec, 1U, out_p, 256U, wr_p) ==
                   LMNK_ERR_POINTER_OVERLAP);
        LMNK_CHECK(all_bytes_equal(arena, sizeof(arena), kSentinel));

        // Overlap 2 & 3: params (incl. Case B tail) overlaps buf_out and written_out
        ExtendedPod<lmnk_container_write_params_t> ext_wp{};
        ext_wp.base = wp;
        ext_wp.base.struct_size = static_cast<uint32_t>(sizeof(wp) + 64U);
        auto* tail_as_out = ext_wp.tail + 16U;
        size_t wr_ok = 0xA5A5A5A5U;
        LMNK_CHECK(lmnk_container_write(&ext_wp.base, &sec, 1U, tail_as_out, 32U, &wr_ok) ==
                   LMNK_ERR_POINTER_OVERLAP);
        LMNK_CHECK(wr_ok == 0xA5A5A5A5U);
        auto* tail_as_wr = static_cast<size_t*>(static_cast<void*>(ext_wp.tail + 16U));
        uint8_t ok_buf[256];
        std::memset(ok_buf, kSentinel, sizeof(ok_buf));
        LMNK_CHECK(lmnk_container_write(&ext_wp.base, &sec, 1U, ok_buf, sizeof(ok_buf),
                                        tail_as_wr) == LMNK_ERR_POINTER_OVERLAP);
        LMNK_CHECK(all_bytes_equal(ok_buf, sizeof(ok_buf), kSentinel));

        // Overlap 4 & 5: sections array overlaps buf_out and written_out
        std::memcpy(arena + 64U, &sec, sizeof(sec));
        auto* sec_in_arena =
            static_cast<const lmnk_section_input_t*>(static_cast<const void*>(arena + 64U));
        LMNK_CHECK(lmnk_container_write(&wp, sec_in_arena, 1U, arena, 256U, &wr_ok) ==
                   LMNK_ERR_POINTER_OVERLAP);
        auto* wr_in_sec = static_cast<size_t*>(static_cast<void*>(arena + 64U));
        LMNK_CHECK(lmnk_container_write(&wp, sec_in_arena, 1U, ok_buf, sizeof(ok_buf), wr_in_sec) ==
                   LMNK_ERR_POINTER_OVERLAP);

        // Overlap 6 & 7: section payload overlaps buf_out and written_out
        lmnk_section_input_t sec_over_out = {
            ok_buf + 16U, 16U, static_cast<uint16_t>(LMNK_SECTION_KERNEL_STATE), 0U, 0U};
        LMNK_CHECK(lmnk_container_write(&wp, &sec_over_out, 1U, ok_buf, sizeof(ok_buf), &wr_ok) ==
                   LMNK_ERR_POINTER_OVERLAP);
        lmnk_section_input_t sec_over_wr = {
            static_cast<const uint8_t*>(static_cast<const void*>(&wr_ok)), sizeof(size_t),
            static_cast<uint16_t>(LMNK_SECTION_KERNEL_STATE), 0U, 0U};
        LMNK_CHECK(lmnk_container_write(&wp, &sec_over_wr, 1U, ok_buf, sizeof(ok_buf), &wr_ok) ==
                   LMNK_ERR_POINTER_OVERLAP);

        // Overlap 8: partial byte-shifted overlap (payload end overlaps buf_out start)
        lmnk_section_input_t sec_shift = {arena + 24U, 24U,
                                          static_cast<uint16_t>(LMNK_SECTION_KERNEL_STATE), 0U, 0U};
        LMNK_CHECK(lmnk_container_write(&wp, &sec_shift, 1U, arena + 40U, 256U, &wr_ok) ==
                   LMNK_ERR_POINTER_OVERLAP);

        // Positive control: shared read-only payload[0] == payload[1] succeeds cleanly
        lmnk_section_input_t shared_secs[2] = {
            {payload_a, sizeof(payload_a), static_cast<uint16_t>(LMNK_SECTION_TRACE_BANK), 0U, 0U},
            {payload_a, sizeof(payload_a), static_cast<uint16_t>(LMNK_SECTION_KERNEL_STATE), 0U,
             0U},
        };
        size_t wr_shared = 0U;
        LMNK_CHECK(lmnk_container_write(&wp, shared_secs, 2U, ok_buf, sizeof(ok_buf), &wr_shared) ==
                   LMNK_OK);
        LMNK_CHECK(wr_shared == 256U);

        // Negative control: descending section kind order is rejected fail-closed.
        lmnk_section_input_t unsorted_secs[2] = {
            {payload_a, sizeof(payload_a), static_cast<uint16_t>(LMNK_SECTION_KERNEL_STATE), 0U,
             0U},
            {payload_a, sizeof(payload_a), static_cast<uint16_t>(LMNK_SECTION_TRACE_BANK), 0U, 0U},
        };
        LMNK_CHECK(lmnk_container_write(&wp, unsorted_secs, 2U, ok_buf, sizeof(ok_buf),
                                        &wr_shared) == LMNK_ERR_INVALID_ARGUMENT);
        tested[15] = true;
    }

    // 17..18: lmnk_container_verify & lmnk_container_find_section overlap + precedence
    {
        std::vector<uint8_t> c = build_three_section_container();
        alignas(16) uint8_t buf[384];
        std::memcpy(buf, c.data(), c.size());
        auto* rep_overlap = static_cast<lmnk_container_verify_report_t*>(static_cast<void*>(buf));
        auto* view_overlap = static_cast<lmnk_container_section_view_t*>(static_cast<void*>(buf));
        uint32_t rsz = static_cast<uint32_t>(sizeof(lmnk_container_verify_report_t));
        uint32_t vsz = static_cast<uint32_t>(sizeof(lmnk_container_section_view_t));
        std::memcpy(buf + 256U, &rsz, sizeof(rsz));
        rep_overlap = static_cast<lmnk_container_verify_report_t*>(static_cast<void*>(buf + 256U));
        uint8_t before[384];
        std::memcpy(before, buf, sizeof(buf));
        LMNK_CHECK(lmnk_container_verify(buf, c.size(), rep_overlap) == LMNK_ERR_POINTER_OVERLAP);
        LMNK_CHECK(std::memcmp(buf, before, sizeof(buf)) == 0);
        tested[16] = true;

        std::memcpy(buf + 256U, &vsz, sizeof(vsz));
        view_overlap = static_cast<lmnk_container_section_view_t*>(static_cast<void*>(buf + 256U));
        std::memcpy(before, buf, sizeof(buf));
        LMNK_CHECK(lmnk_container_find_section(buf, c.size(), 1U, view_overlap) ==
                   LMNK_ERR_POINTER_OVERLAP);
        LMNK_CHECK(std::memcmp(buf, before, sizeof(buf)) == 0);
        tested[17] = true;
    }

    for (bool ok : tested) {
        LMNK_CHECK(ok);
    }
}

// ===========================================================================
// Pillar 3: Secret Confinement, Alternating 0-bit NI, & Multi-Stage Taint
// ===========================================================================
void test_pillar3_confinement_ni_and_taint_chain() {
    // 1. PublicOnly rejects CONFINED; eval_public_default rejects SECRET/LOCAL_ONLY/NO_EGRESS
    {
        lmnk_shadow_select_params_t sp =
            build_valid_shadow_params(static_cast<uint8_t>(LMNK_SHADOW_ZONE_PUBLIC_ONLY));
        sp.branches[1].flags = static_cast<uint8_t>(LMNK_SHADOW_BRANCH_FLAG_CONFINED);
        lmnk_shadow_verdict_t v;
        fill_sentinel_pod(v);
        v.struct_size = static_cast<uint32_t>(sizeof(v));
        const lmnk_shadow_verdict_t v_before = v;
        LMNK_CHECK(lmnk_shadow_select_best(&sp, &v) == LMNK_ERR_LOCAL_CONTAMINATION);
        LMNK_CHECK(bytes_equal(v, v_before));

        const uint8_t bad_tags[2] = {static_cast<uint8_t>(LMNK_POLICY_TAG_SECRET),
                                     static_cast<uint8_t>(LMNK_POLICY_TAG_LOCAL_ONLY)};
        for (uint8_t tag : bad_tags) {
            lmnk_public_eval_params_t pub = lmnk_public_eval_params_init();
            pub.raw_lanes4 = LMNK_PACK_LANES4(LMNK_LACUNA_INTERIOR, 0U, 0U, 0U);
            pub.active_mask = 0x01U;
            pub.policy_tag = tag;
            pub.confidence_q7 = 100U;
            lmnk_boundary_pulse_t pulse;
            fill_sentinel_pod(pulse);
            const lmnk_boundary_pulse_t p_before = pulse;
            LMNK_CHECK(lmnk_eval_public_default(&pub, &pulse) == LMNK_ERR_LOCAL_CONTAMINATION);
            LMNK_CHECK(bytes_equal(pulse, p_before));
        }

        const uint8_t bad_restricts[2] = {static_cast<uint8_t>(LMNK_RESTRICT_LOCAL_ONLY),
                                          static_cast<uint8_t>(LMNK_RESTRICT_NO_EGRESS)};
        for (uint8_t rm : bad_restricts) {
            lmnk_public_eval_params_t pub = lmnk_public_eval_params_init();
            pub.raw_lanes4 = LMNK_PACK_LANES4(LMNK_LACUNA_INTERIOR, 0U, 0U, 0U);
            pub.active_mask = 0x01U;
            pub.restrict_mask = rm;
            pub.confidence_q7 = 100U;
            lmnk_boundary_pulse_t pulse;
            fill_sentinel_pod(pulse);
            const lmnk_boundary_pulse_t p_before = pulse;
            LMNK_CHECK(lmnk_eval_public_default(&pub, &pulse) == LMNK_ERR_LOCAL_CONTAMINATION);
            LMNK_CHECK(bytes_equal(pulse, p_before));
        }
    }

    // 2. Alternating 256 Confined canary calls vs. PublicOnly -> bit-exact 0-bit NI
    {
        const lmnk_shadow_select_params_t pub_p =
            build_valid_shadow_params(static_cast<uint8_t>(LMNK_SHADOW_ZONE_PUBLIC_ONLY));
        lmnk_shadow_verdict_t ref_v = lmnk_shadow_verdict_init();
        LMNK_CHECK(lmnk_shadow_select_best(&pub_p, &ref_v) == LMNK_OK);

        for (uint32_t r = 0U; r < 256U; ++r) {
            lmnk_shadow_select_params_t conf_p = lmnk_shadow_select_params_init();
            conf_p.zone_mode = static_cast<uint8_t>(LMNK_SHADOW_ZONE_CONFINED);
            conf_p.active_mask = 0x0FU;
            for (uint32_t s = 0U; s < 4U; ++s) {
                conf_p.branches[s] = {static_cast<uint8_t>(LMNK_LACUNA_INTERIOR),
                                      static_cast<uint8_t>(LMNK_SHADOW_BRANCH_FLAG_CONFINED),
                                      0U,
                                      0xCAFE0000U + r * 4U + s,
                                      0xDEAD0000U + r * 4U + s,
                                      0U};
            }
            lmnk_shadow_verdict_t conf_v = lmnk_shadow_verdict_init();
            LMNK_CHECK(lmnk_shadow_select_best(&conf_p, &conf_v) == LMNK_OK);
            LMNK_CHECK(conf_v.selected_branch_tag == 0xDEAD0000U + r * 4U);

            lmnk_shadow_verdict_t pub_v = lmnk_shadow_verdict_init();
            LMNK_CHECK(lmnk_shadow_select_best(&pub_p, &pub_v) == LMNK_OK);
            LMNK_CHECK(bytes_equal(pub_v, ref_v));
        }
    }

    // 3. Multi-stage TraceBank(INIT -> DEPOSIT secret -> DECAY -> RECALL) -> KernelStep
    //    followed immediately by non-secret positive control proving non-vacuous veto!
    {
        lmnk_trace_bank_t bank{};
        lmnk_trace_bank_step_params_t tp = lmnk_trace_bank_step_params_init();
        lmnk_trace_bank_step_result_t tr = lmnk_trace_bank_step_result_init();
        tp.op = LMNK_TRACE_OP_INIT;
        LMNK_CHECK(lmnk_trace_bank_step(&bank, &tp, &tr) == LMNK_OK);

        tp = lmnk_trace_bank_step_params_init();
        tp.op = LMNK_TRACE_OP_DEPOSIT;
        tp.id = 42U;
        tp.locality_sig = 0xAABBCCDDU;
        tp.policy_tag = static_cast<uint8_t>(LMNK_POLICY_TAG_SECRET);
        tp.restrict_mask = static_cast<uint8_t>(LMNK_RESTRICT_PINNED);
        tp.amount_q7 = 80U;
        tp.floor_q7 = 50U;
        LMNK_CHECK(lmnk_trace_bank_step(&bank, &tp, &tr) == LMNK_OK);

        tp = lmnk_trace_bank_step_params_init();
        tp.op = LMNK_TRACE_OP_DECAY;
        tp.decay_shift = 2U;
        LMNK_CHECK(lmnk_trace_bank_step(&bank, &tp, &tr) == LMNK_OK);

        tp = lmnk_trace_bank_step_params_init();
        tp.op = LMNK_TRACE_OP_RECALL;
        tp.locality_sig = 0xAABBCCDDU;
        tp.sig_band_mask = LMNK_FULL_SIG_MASK;
        tp.threshold_q7 = 1U;
        tp.emit_cost_q7 = 20U;
        LMNK_CHECK(lmnk_trace_bank_step(&bank, &tp, &tr) == LMNK_OK);
        LMNK_CHECK(tr.found == 1U && tr.id == 42U);
        LMNK_CHECK((tr.policy_tag & LMNK_POLICY_TAG_SECRET) != 0U);

        // Build 2-port single-lane egress topology where junction resolves link (0 -> 1).
        lmnk_space_topology_t topo{};
        topo.port_count = 2U;
        topo.ports[0] = {0U, 0U, static_cast<uint8_t>(LMNK_PORT_ROLE_ANCHOR), 0U};
        topo.ports[1] = {static_cast<uint8_t>(LMNK_POLICY_TAG_EGRESS_SINK), 0U, 0U, 0U};
        topo.lane_count = 1U;
        topo.lanes[0] = {
            0x0003U, 0x0001U, 100U, static_cast<uint8_t>(LMNK_LANE_FLAG_EGRESS_PATH), {0U, 0U}};
        topo.tag_clauses[0] = {static_cast<uint8_t>(LMNK_POLICY_TAG_TAINTED_EGRESS_TRIAD),
                               static_cast<uint8_t>(LMNK_POLICY_TAG_TAINTED_EGRESS_TRIAD)};
        LMNK_CHECK(lmnk_topology_finalize(&topo) == LMNK_OK);

        lmnk_kernel_policy_t pol = build_valid_policy();
        pol.contact_lens.reference_sig = 0xAABBCCDDU;
        pol.contact_lens.sig_band_mask = LMNK_FULL_SIG_MASK;

        auto run_chain = [&](uint8_t recalled_tag, lmnk_boundary_pulse_t& out_pulse,
                             lmnk_kernel_step_decision_t& out_dec) {
            lmnk_kernel_state_t st{};
            LMNK_CHECK(lmnk_kernel_state_init(4096U, 0U, &st) == LMNK_OK);
            lmnk_kernel_step_params_t par = lmnk_kernel_step_params_init();
            par.scope = {0x0003U, 0x0003U, 0x0003U, 0U};
            par.load_sample_q15 = 4096U;
            par.lane_scores_q7[0] = 100U;
            par.observations[0].locality_sig = 0xAABBCCDDU;
            par.observations[0].lacuna_code = static_cast<uint8_t>(LMNK_LACUNA_EXTERIOR);
            par.observations[0].policy_tag =
                static_cast<uint8_t>(recalled_tag | LMNK_POLICY_TAG_UNTRUSTED_IN);
            par.observations[0].confidence_q7 = 100U;
            par.observations[1].locality_sig = 0xAABBCCDDU;
            par.observations[1].lacuna_code = static_cast<uint8_t>(LMNK_LACUNA_EXTERIOR);
            par.observations[1].policy_tag = static_cast<uint8_t>(LMNK_POLICY_TAG_EGRESS_SINK);
            par.observations[1].confidence_q7 = 100U;
            out_dec = lmnk_kernel_step_decision_init();
            LMNK_CHECK(lmnk_kernel_step(&topo, &pol, &st, &par, &out_pulse, &out_dec) == LMNK_OK);
        };

        // Tainted run (recalled SECRET + UNTRUSTED_IN + EGRESS_SINK): 0 clearances, veto latched
        lmnk_boundary_pulse_t tainted_pulse{};
        lmnk_kernel_step_decision_t tainted_dec{};
        run_chain(tr.policy_tag, tainted_pulse, tainted_dec);
        LMNK_CHECK(tainted_dec.action_clearance_count == 0U);
        LMNK_CHECK(tainted_dec.commit_clearance_count == 0U);
        LMNK_CHECK((tainted_dec.decision_flags & LMNK_DECISION_FLAG_TURN_TAINT_VETOED) != 0U);
        LMNK_CHECK((tainted_pulse.selected_port_mask & 0x0002U) == 0U);
        LMNK_CHECK((tainted_pulse.pulse_flags & LMNK_PULSE_FLAG_POLICY_VETO) != 0U);
        LMNK_CHECK(tainted_pulse.trigger_code == LMNK_PULSE_TRIGGER_POLICY_VETO);

        // Positive control (identical call with ONLY SECRET stripped): Action clearance granted!
        lmnk_boundary_pulse_t clean_pulse{};
        lmnk_kernel_step_decision_t clean_dec{};
        run_chain(static_cast<uint8_t>(tr.policy_tag & ~LMNK_POLICY_TAG_SECRET), clean_pulse,
                  clean_dec);
        LMNK_CHECK(clean_dec.action_clearance_count > 0U);
        LMNK_CHECK((clean_dec.decision_flags & LMNK_DECISION_FLAG_TURN_TAINT_VETOED) == 0U);
        LMNK_CHECK((clean_pulse.selected_port_mask & 0x0002U) != 0U);
        LMNK_CHECK((clean_pulse.pulse_flags & LMNK_PULSE_FLAG_POLICY_VETO) == 0U);
    }
}

// ===========================================================================
// Pillar 4: Full-Region 1-Bit Tamper, Size-Query TOCTOU, & Zero-MiB DoS
// ===========================================================================
void test_pillar4_container_bitflip_toctou_dos() {
    // 1. Exhaustive 1-bit flip across every byte of header, section table, padding, & payloads
    const std::vector<uint8_t> good = build_three_section_container();
    for (size_t pos = 0U; pos < good.size(); ++pos) {
        std::vector<uint8_t> mutated = good;
        mutated[pos] ^= static_cast<uint8_t>(1U << (pos % 8U));

        lmnk_container_verify_report_t rep;
        fill_sentinel_pod(rep);
        rep.struct_size = static_cast<uint32_t>(sizeof(rep));
        const lmnk_container_verify_report_t rep_before = rep;
        const lmnk_status_t vrc = lmnk_container_verify(mutated.data(), mutated.size(), &rep);
        LMNK_CHECK(vrc != LMNK_OK);
        LMNK_CHECK(bytes_equal(rep, rep_before));

        lmnk_container_section_view_t view;
        fill_sentinel_pod(view);
        view.struct_size = static_cast<uint32_t>(sizeof(view));
        const lmnk_container_section_view_t view_before = view;
        const lmnk_status_t frc =
            lmnk_container_find_section(mutated.data(), mutated.size(),
                                        static_cast<uint16_t>(LMNK_SECTION_CONTENT_HASH), &view);
        LMNK_CHECK(frc != LMNK_OK);
        LMNK_CHECK(bytes_equal(view, view_before));
    }

    // 2. Size-query -> write TOCTOU mutations (grow, same-len edit, dup kind, shrink)
    {
        uint8_t p1[16] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
        uint8_t p2[80];
        std::memset(p2, 0x33, sizeof(p2));
        lmnk_container_write_params_t wp = lmnk_container_write_params_init();
        wp.profile_kind = static_cast<uint16_t>(LMNK_CONTAINER_PROFILE_STATE);
        wp.container_flags = LMNK_CONTAINER_FLAG_SNAPSHOT;

        lmnk_section_input_t secs[2] = {
            {p1, sizeof(p1), static_cast<uint16_t>(LMNK_SECTION_TRACE_BANK), 0U, 0U},
            {p1, sizeof(p1), static_cast<uint16_t>(LMNK_SECTION_KERNEL_STATE), 0U, 0U},
        };
        size_t req = 0U;
        LMNK_CHECK(lmnk_container_write(&wp, secs, 2U, nullptr, 0U, &req) == LMNK_OK);
        LMNK_CHECK(req == 256U);

        // (a) Growth TOCTOU -> -5, BOTH buf_out AND *written_out untouched
        std::vector<uint8_t> buf(req, kSentinel);
        const std::vector<uint8_t> buf_before = buf;
        size_t wr = 0xA5A5A5A5U;
        secs[1].payload = p2;
        secs[1].payload_len = sizeof(p2);
        LMNK_CHECK(lmnk_container_write(&wp, secs, 2U, buf.data(), buf.size(), &wr) ==
                   LMNK_ERR_BUFFER_TOO_SMALL);
        LMNK_CHECK(wr == 0xA5A5A5A5U);
        LMNK_CHECK(buf == buf_before);

        // (b) Same-length content mutation -> LMNK_OK with recomputed CRC32
        secs[1].payload = p1;
        secs[1].payload_len = sizeof(p1);
        p1[0] ^= 0xFFU;
        LMNK_CHECK(lmnk_container_write(&wp, secs, 2U, buf.data(), buf.size(), &wr) == LMNK_OK);
        LMNK_CHECK(wr == req);
        lmnk_container_verify_report_t rep = lmnk_container_verify_report_init();
        LMNK_CHECK(lmnk_container_verify(buf.data(), wr, &rep) == LMNK_OK);
        lmnk_container_section_view_t view = lmnk_container_section_view_init();
        LMNK_CHECK(lmnk_container_find_section(buf.data(), wr,
                                               static_cast<uint16_t>(LMNK_SECTION_KERNEL_STATE),
                                               &view) == LMNK_OK);
        LMNK_CHECK(buf[view.offset] == p1[0]);

        // (c) Duplicate kind TOCTOU -> -1, BOTH buf_out AND *written_out untouched
        std::fill(buf.begin(), buf.end(), kSentinel);
        wr = 0xA5A5A5A5U;
        secs[1].kind = static_cast<uint16_t>(LMNK_SECTION_TRACE_BANK);
        LMNK_CHECK(lmnk_container_write(&wp, secs, 2U, buf.data(), buf.size(), &wr) ==
                   LMNK_ERR_INVALID_ARGUMENT);
        LMNK_CHECK(wr == 0xA5A5A5A5U);
        LMNK_CHECK(buf == buf_before);

        // (d) Shrink TOCTOU -> LMNK_OK with smaller written size
        LMNK_CHECK(lmnk_container_write(&wp, secs, 1U, buf.data(), buf.size(), &wr) == LMNK_OK);
        LMNK_CHECK(wr == 192U);
        LMNK_CHECK(lmnk_container_verify(buf.data(), wr, &rep) == LMNK_OK);
        LMNK_CHECK(rep.section_count == 1U);
    }

    // 3. Zero-MiB DoS boundaries: 0 secs, 33 secs, 0xFF03, > 64 MiB without allocating 64 MiB
    {
        lmnk_container_write_params_t wp = lmnk_container_write_params_init();
        wp.profile_kind = static_cast<uint16_t>(LMNK_CONTAINER_PROFILE_STATE);
        wp.container_flags = LMNK_CONTAINER_FLAG_SNAPSHOT;

        // 0 sections -> valid 64 B header-only container
        uint8_t hdr_only[64]{};
        size_t wr = 0U;
        LMNK_CHECK(lmnk_container_write(&wp, nullptr, 0U, hdr_only, sizeof(hdr_only), &wr) ==
                   LMNK_OK);
        LMNK_CHECK(wr == 64U);
        lmnk_container_verify_report_t rep = lmnk_container_verify_report_init();
        LMNK_CHECK(lmnk_container_verify(hdr_only, wr, &rep) == LMNK_OK);
        LMNK_CHECK(rep.section_count == 0U);

        // 33 sections -> -1
        const uint8_t tiny[64]{};
        lmnk_section_input_t secs33[33]{};
        for (size_t i = 0U; i < 33U; ++i) {
            secs33[i] = {tiny, 1U, static_cast<uint16_t>(0x8000U + i), 0U, 0U};
        }
        size_t sentinel_wr = 0xA5A5A5A5U;
        LMNK_CHECK(lmnk_container_write(&wp, secs33, 33U, nullptr, 0U, &sentinel_wr) ==
                   LMNK_ERR_INVALID_ARGUMENT);
        LMNK_CHECK(sentinel_wr == 0xA5A5A5A5U);

        // Unknown security section 0xFF03 -> -1
        lmnk_section_input_t sec_bad_kind = {tiny, 4U, 0xFF03U, 0U, 0U};
        LMNK_CHECK(lmnk_container_write(&wp, &sec_bad_kind, 1U, nullptr, 0U, &sentinel_wr) ==
                   LMNK_ERR_INVALID_ARGUMENT);
        LMNK_CHECK(sentinel_wr == 0xA5A5A5A5U);

        // > 64 MiB passed with 64-byte stack buffer (must fail at Stage 3a with 0 MiB read)
        const size_t over_cap = static_cast<size_t>(LMNK_MAX_CONTAINER_BYTES) + 1U;
        fill_sentinel_pod(rep);
        rep.struct_size = static_cast<uint32_t>(sizeof(rep));
        const lmnk_container_verify_report_t rep_before = rep;
        LMNK_CHECK(lmnk_container_verify(tiny, over_cap, &rep) == LMNK_ERR_INVALID_ARGUMENT);
        LMNK_CHECK(bytes_equal(rep, rep_before));

        lmnk_container_section_view_t view;
        fill_sentinel_pod(view);
        view.struct_size = static_cast<uint32_t>(sizeof(view));
        const lmnk_container_section_view_t view_before = view;
        LMNK_CHECK(lmnk_container_find_section(tiny, over_cap, 1U, &view) ==
                   LMNK_ERR_INVALID_ARGUMENT);
        LMNK_CHECK(bytes_equal(view, view_before));

        lmnk_section_input_t sec_over = {tiny, over_cap,
                                         static_cast<uint16_t>(LMNK_SECTION_KERNEL_STATE), 0U, 0U};
        LMNK_CHECK(lmnk_container_write(&wp, &sec_over, 1U, nullptr, 0U, &sentinel_wr) ==
                   LMNK_ERR_INVALID_ARGUMENT);
        LMNK_CHECK(sentinel_wr == 0xA5A5A5A5U);
    }
}

// ===========================================================================
// Pillar 5: Counterfactual Absorption, Skip-Validate Eval, & Error-Storm
// ===========================================================================
void test_pillar5_algebra_and_error_storm_survival() {
    const lmnk_lacuna_rule_table_t tbl = build_lossless_join_table();

    // 1. Mirror lane symmetry & Undefined absorption across all 256 states
    uint32_t undef_states = 0U;
    for (uint32_t s = 0U; s < 256U; ++s) {
        const uint8_t l0 = static_cast<uint8_t>(s & 0x03U);
        const uint8_t l1 = static_cast<uint8_t>((s >> 2U) & 0x03U);
        const uint8_t l2 = static_cast<uint8_t>((s >> 4U) & 0x03U);
        const uint8_t l3 = static_cast<uint8_t>((s >> 6U) & 0x03U);
        const uint8_t mirrored = LMNK_PACK_LANES4(l3, l2, l1, l0);
        uint8_t out_a = 0xFFU;
        uint8_t out_b = 0xFFU;
        LMNK_CHECK(lmnk_lacuna_table_eval(&tbl, static_cast<uint8_t>(s), 0x0FU, &out_a) == LMNK_OK);
        LMNK_CHECK(lmnk_lacuna_table_eval(&tbl, mirrored, 0x0FU, &out_b) == LMNK_OK);
        LMNK_CHECK(out_a == out_b);
        if (l0 == LMNK_LACUNA_UNDEFINED || l1 == LMNK_LACUNA_UNDEFINED ||
            l2 == LMNK_LACUNA_UNDEFINED || l3 == LMNK_LACUNA_UNDEFINED) {
            LMNK_CHECK(out_a == LMNK_LACUNA_UNDEFINED);
            ++undef_states;
        }
    }
    LMNK_CHECK(undef_states == 175U);

    // 2. Skip validate(): corrupted 64 B table passed directly to eval -> -10 + sentinel intact
    {
        lmnk_lacuna_rule_table_t broken = tbl;
        const uint8_t undef_lanes = LMNK_PACK_LANES4(LMNK_LACUNA_UNDEFINED, 0U, 0U, 0U);
        const uint32_t idx = undef_lanes >> 2U;
        const uint32_t shift = (undef_lanes & 0x03U) << 1U;
        broken.packed[idx] =
            static_cast<uint8_t>((broken.packed[idx] & ~(0x03U << shift)) | (2U << shift));
        uint8_t out = kSentinel;
        LMNK_CHECK(lmnk_lacuna_table_eval(&broken, undef_lanes, 0x01U, &out) ==
                   LMNK_ERR_INVALID_STATE);
        LMNK_CHECK(out == kSentinel);
    }

    // 3. Error storm (policy conflict, missing required_mask, bank saturation, bad sizes) ->
    //    immediate clean convergence on subsequent valid calls
    {
        lmnk_shadow_verdict_t v = lmnk_shadow_verdict_init();
        lmnk_shadow_select_params_t bad_pol =
            build_valid_shadow_params(static_cast<uint8_t>(LMNK_SHADOW_ZONE_PUBLIC_ONLY));
        bad_pol.branches[0].flags =
            static_cast<uint8_t>(LMNK_SHADOW_BRANCH_FLAG_VETOED | LMNK_SHADOW_BRANCH_FLAG_MASKED);
        LMNK_CHECK(lmnk_shadow_select_best(&bad_pol, &v) == LMNK_ERR_POLICY_INVALID);

        lmnk_shadow_select_params_t req_veto =
            build_valid_shadow_params(static_cast<uint8_t>(LMNK_SHADOW_ZONE_PUBLIC_ONLY));
        req_veto.required_mask = 0x01U;
        req_veto.branches[0].flags = static_cast<uint8_t>(LMNK_SHADOW_BRANCH_FLAG_VETOED);
        LMNK_CHECK(lmnk_shadow_select_best(&req_veto, &v) == LMNK_OK);
        LMNK_CHECK(v.status == LMNK_SHADOW_STATUS_UNDEFINED &&
                   v.outcome_lacuna == LMNK_LACUNA_UNDEFINED);

        // All-MASKED active frame resolves cleanly to Evaluated / Unobserved (non-Undefined).
        lmnk_shadow_select_params_t all_masked = lmnk_shadow_select_params_init();
        all_masked.zone_mode = static_cast<uint8_t>(LMNK_SHADOW_ZONE_PUBLIC_ONLY);
        all_masked.active_mask = 0x01U;
        all_masked.required_mask = 0x01U;
        all_masked.branches[0] = {static_cast<uint8_t>(LMNK_LACUNA_INTERIOR),
                                  static_cast<uint8_t>(LMNK_SHADOW_BRANCH_FLAG_MASKED),
                                  0U,
                                  10U,
                                  1U,
                                  0U};
        LMNK_CHECK(lmnk_shadow_select_best(&all_masked, &v) == LMNK_OK);
        LMNK_CHECK(v.status == LMNK_SHADOW_STATUS_EVALUATED &&
                   v.outcome_lacuna == LMNK_LACUNA_UNOBSERVED &&
                   v.selected_slot == LMNK_SHADOW_NO_SELECTION);

        // Saturate TraceBank<16> -> 17th deposit fails with -12 without corrupting bank
        lmnk_trace_bank_t bank{};
        lmnk_trace_bank_step_params_t tp = lmnk_trace_bank_step_params_init();
        lmnk_trace_bank_step_result_t tr = lmnk_trace_bank_step_result_init();
        tp.op = LMNK_TRACE_OP_INIT;
        LMNK_CHECK(lmnk_trace_bank_step(&bank, &tp, &tr) == LMNK_OK);
        for (uint32_t i = 0U; i < LMNK_TRACE_BANK_CAPACITY; ++i) {
            tp = lmnk_trace_bank_step_params_init();
            tp.op = LMNK_TRACE_OP_DEPOSIT;
            tp.id = 100U + i;
            tp.locality_sig = 0x1000U + i;
            tp.restrict_mask = static_cast<uint8_t>(LMNK_RESTRICT_PINNED);
            tp.amount_q7 = 50U;
            tp.floor_q7 = 20U;
            LMNK_CHECK(lmnk_trace_bank_step(&bank, &tp, &tr) == LMNK_OK);
        }
        const lmnk_trace_bank_t full_before = bank;
        tp.id = 999U;
        LMNK_CHECK(lmnk_trace_bank_step(&bank, &tp, &tr) == LMNK_ERR_CAPACITY_EXHAUSTED);
        LMNK_CHECK(bytes_equal(bank, full_before));

        // Immediate valid Shadow call converges cleanly
        const lmnk_shadow_select_params_t good_sp =
            build_valid_shadow_params(static_cast<uint8_t>(LMNK_SHADOW_ZONE_PUBLIC_ONLY));
        LMNK_CHECK(lmnk_shadow_select_best(&good_sp, &v) == LMNK_OK);
        LMNK_CHECK(v.status == LMNK_SHADOW_STATUS_EVALUATED && v.selected_slot == 0U &&
                   v.selected_branch_tag == 101U);
    }
}

// ===========================================================================
// Pillar 6: 8-Thread Concurrent Storm & Uninitialized 0xCC Garbage Tolerance
// ===========================================================================
struct ThreadDigest {
    lmnk_kernel_state_t final_state;
    lmnk_boundary_pulse_t last_pulse;
    lmnk_shadow_verdict_t last_pub_verdict;
    lmnk_shadow_verdict_t last_conf_verdict;
    lmnk_bound_summary_t last_bound;
    uint32_t container_header_crc;
    uint32_t ok_count;
    uint32_t err_count;
};

ThreadDigest run_worker_workload(const lmnk_space_topology_t& shared_topo,
                                 const lmnk_lacuna_rule_table_t& shared_tbl,
                                 const std::vector<uint8_t>& shared_container,
                                 uint32_t iterations) {
    ThreadDigest digest{};
    const lmnk_kernel_policy_t pol = build_valid_policy();
    LMNK_CHECK(lmnk_kernel_state_init(8192U, 0U, &digest.final_state) == LMNK_OK);

    lmnk_trace_bank_t tbank{};
    lmnk_trace_bank_step_params_t tp = lmnk_trace_bank_step_params_init();
    lmnk_trace_bank_step_result_t tr = lmnk_trace_bank_step_result_init();
    tp.op = LMNK_TRACE_OP_INIT;
    LMNK_CHECK(lmnk_trace_bank_step(&tbank, &tp, &tr) == LMNK_OK);

    lmnk_bound_bank_t bbank{};
    lmnk_bound_bank_observe_params_t bp = build_valid_bound_init_params();
    LMNK_CHECK(lmnk_bound_bank_observe(&bbank, &bp, &digest.last_bound) == LMNK_OK);

    for (uint32_t i = 0U; i < iterations; ++i) {
        lmnk_kernel_step_params_t par = build_valid_step_params();
        par.load_sample_q15 = static_cast<uint16_t>(4096U + (i % 64U) * 128U);
        lmnk_kernel_step_decision_t dec = lmnk_kernel_step_decision_init();
        LMNK_CHECK(lmnk_kernel_step(&shared_topo, &pol, &digest.final_state, &par,
                                    &digest.last_pulse, &dec) == LMNK_OK);
        ++digest.ok_count;

        uint8_t lac = 0xFFU;
        LMNK_CHECK(lmnk_lacuna_table_eval(&shared_tbl, static_cast<uint8_t>(i & 0xFFU), 0x0FU,
                                          &lac) == LMNK_OK);
        ++digest.ok_count;

        lmnk_shadow_select_params_t sp_pub =
            build_valid_shadow_params(static_cast<uint8_t>(LMNK_SHADOW_ZONE_PUBLIC_ONLY));
        sp_pub.branches[0].cost = 10U + (i % 32U);
        digest.last_pub_verdict = lmnk_shadow_verdict_init();
        LMNK_CHECK(lmnk_shadow_select_best(&sp_pub, &digest.last_pub_verdict) == LMNK_OK);
        ++digest.ok_count;

        lmnk_shadow_select_params_t sp_conf =
            build_valid_shadow_params(static_cast<uint8_t>(LMNK_SHADOW_ZONE_CONFINED));
        sp_conf.branches[0].flags = static_cast<uint8_t>(LMNK_SHADOW_BRANCH_FLAG_CONFINED);
        sp_conf.branches[0].branch_tag = 0x5000U + i;
        digest.last_conf_verdict = lmnk_shadow_verdict_init();
        LMNK_CHECK(lmnk_shadow_select_best(&sp_conf, &digest.last_conf_verdict) == LMNK_OK);
        ++digest.ok_count;

        // Deliberate error call interleaved on every tick
        lmnk_shadow_select_params_t sp_bad = sp_pub;
        sp_bad.branches[0].flags = static_cast<uint8_t>(LMNK_SHADOW_BRANCH_FLAG_CONFINED);
        lmnk_shadow_verdict_t v_dummy = lmnk_shadow_verdict_init();
        LMNK_CHECK(lmnk_shadow_select_best(&sp_bad, &v_dummy) == LMNK_ERR_LOCAL_CONTAMINATION);
        ++digest.err_count;

        bp.op = LMNK_BOUND_OP_OBSERVE;
        bp.samples_q15[0] = static_cast<uint16_t>(6000U + (i % 16U) * 256U);
        bp.samples_q15[1] = static_cast<uint16_t>(7000U + (i % 16U) * 128U);
        LMNK_CHECK(lmnk_bound_bank_observe(&bbank, &bp, &digest.last_bound) == LMNK_OK);
        ++digest.ok_count;

        lmnk_container_verify_report_t rep = lmnk_container_verify_report_init();
        LMNK_CHECK(lmnk_container_verify(shared_container.data(), shared_container.size(), &rep) ==
                   LMNK_OK);
        digest.container_header_crc = rep.header_crc32;
        ++digest.ok_count;
    }
    return digest;
}

void test_pillar6_concurrency_and_uninit_garbage() {
    // 1. 0xCC stack garbage tolerance across init helpers and outputs
    {
        lmnk_abi_info_t info;
        std::memset(&info, 0xCC, sizeof(info));
        info = lmnk_abi_info_init();
        LMNK_CHECK(lmnk_abi_info(&info) == LMNK_OK);
        LMNK_CHECK(info.reserved_tail == 0ULL);

        lmnk_kernel_state_t st;
        std::memset(&st, 0xCC, sizeof(st));
        LMNK_CHECK(lmnk_kernel_state_init(4096U, 0U, &st) == LMNK_OK);
        LMNK_CHECK(st.reserved[0] == 0U && st.reserved[1] == 0U && st.reserved[2] == 0U &&
                   st.reserved[3] == 0U);

        lmnk_boundary_pulse_t pulse;
        std::memset(&pulse, 0xCC, sizeof(pulse));
        lmnk_public_eval_params_t pub;
        std::memset(&pub, 0xCC, sizeof(pub));
        pub = lmnk_public_eval_params_init();
        pub.raw_lanes4 = LMNK_PACK_LANES4(LMNK_LACUNA_INTERIOR, 0U, 0U, 0U);
        pub.active_mask = 0x01U;
        pub.confidence_q7 = 100U;
        LMNK_CHECK(lmnk_eval_public_default(&pub, &pulse) == LMNK_OK);
        LMNK_CHECK(all_bytes_equal(pulse.reserved, sizeof(pulse.reserved), 0U));
    }

    // 2. 8-thread concurrent storm vs. single-thread reference (250 iterations/thread)
    const lmnk_space_topology_t shared_topo = build_valid_topology();
    const lmnk_lacuna_rule_table_t shared_tbl = build_lossless_join_table();
    const std::vector<uint8_t> shared_container = build_three_section_container();

    constexpr uint32_t kIters = 250U;
    constexpr size_t kThreads = 8U;
    const ThreadDigest reference =
        run_worker_workload(shared_topo, shared_tbl, shared_container, kIters);

    std::array<ThreadDigest, kThreads> results{};
    std::vector<std::thread> workers;
    workers.reserve(kThreads);
    for (size_t t = 0U; t < kThreads; ++t) {
        workers.emplace_back([&, t]() {
            results[t] = run_worker_workload(shared_topo, shared_tbl, shared_container, kIters);
        });
    }
    for (std::thread& w : workers) {
        w.join();
    }

    for (size_t t = 0U; t < kThreads; ++t) {
        LMNK_CHECK(bytes_equal(results[t].final_state, reference.final_state));
        LMNK_CHECK(bytes_equal(results[t].last_pulse, reference.last_pulse));
        LMNK_CHECK(bytes_equal(results[t].last_pub_verdict, reference.last_pub_verdict));
        LMNK_CHECK(bytes_equal(results[t].last_conf_verdict, reference.last_conf_verdict));
        LMNK_CHECK(bytes_equal(results[t].last_bound, reference.last_bound));
        LMNK_CHECK(results[t].container_header_crc == reference.container_header_crc);
        LMNK_CHECK(results[t].ok_count == reference.ok_count);
        LMNK_CHECK(results[t].err_count == reference.err_count);
    }
}

} // namespace

int main() {
    test_pillar1_prefix_compat_and_handshake();
    test_pillar2_error_atomicity_and_precedence();
    test_pillar3_confinement_ni_and_taint_chain();
    test_pillar4_container_bitflip_toctou_dos();
    test_pillar5_algebra_and_error_storm_survival();
    test_pillar6_concurrency_and_uninit_garbage();
    std::printf("All LiminiKa v0.11.0 6-pillar C++20 adversarial FFI tests passed.\n");
    return 0;
}
