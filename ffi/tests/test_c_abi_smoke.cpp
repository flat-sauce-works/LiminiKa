// name: ffi/tests/test_c_abi_smoke.cpp
// SPDX-License-Identifier: MIT OR Apache-2.0

/**
 * @file test_c_abi_smoke.cpp
 * @brief End-to-end C++20 ABI layout, parity, and adversarial verification for LiminiKa v0.8.0
 *        (`0x00000800`, 14 `extern "C"` exports).
 */

#include <liminika/lmnk_abi.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

// ---------------------------------------------------------------------------
// Compile-time layout, alignment & offsetof parity assertions (vs Rust types)
// ---------------------------------------------------------------------------
static_assert(LMNK_ABI_VERSION_HEX == 0x00000800U);
static_assert(LMNK_CPLUSPLUS >= 202002L);
static_assert(noexcept(lmnk_abi_version_hex()));
static_assert(sizeof(lmnk_abi_info_t) == 64U && alignof(lmnk_abi_info_t) == 8U);
static_assert(offsetof(lmnk_abi_info_t, capability_flags) == 8U);
static_assert(offsetof(lmnk_abi_info_t, size_port_observation) == 24U);
static_assert(offsetof(lmnk_abi_info_t, size_horizon_map) == 52U);

static_assert(sizeof(lmnk_port_observation_t) == 16U && alignof(lmnk_port_observation_t) == 4U);
static_assert(offsetof(lmnk_port_observation_t, pressure_q15) == 4U);
static_assert(offsetof(lmnk_port_observation_t, source_epoch_low16) == 6U);
static_assert(offsetof(lmnk_port_observation_t, lacuna_code) == 8U);
static_assert(offsetof(lmnk_port_observation_t, obs_flags) == 14U);
static_assert(offsetof(lmnk_port_observation_t, age_epochs) == 15U);

static_assert(sizeof(lmnk_boundary_pulse_t) == 64U && alignof(lmnk_boundary_pulse_t) == 64U);
static_assert(offsetof(lmnk_boundary_pulse_t, parent_delta_epochs) == 8U);
static_assert(offsetof(lmnk_boundary_pulse_t, source_port_mask) == 12U);
static_assert(offsetof(lmnk_boundary_pulse_t, egress_blocked_mask) == 20U);
static_assert(offsetof(lmnk_boundary_pulse_t, pressure_q15) == 22U);
static_assert(offsetof(lmnk_boundary_pulse_t, pulse_flags) == 26U);
static_assert(offsetof(lmnk_boundary_pulse_t, tension_port_mask) == 28U);
static_assert(offsetof(lmnk_boundary_pulse_t, domain_tag) == 30U);
static_assert(offsetof(lmnk_boundary_pulse_t, active_lane_mask) == 32U);
static_assert(offsetof(lmnk_boundary_pulse_t, state_code) == 38U);
static_assert(offsetof(lmnk_boundary_pulse_t, tension_q7) == 49U);
static_assert(offsetof(lmnk_boundary_pulse_t, tension_kind) == 50U);
static_assert(offsetof(lmnk_boundary_pulse_t, ensemble_spread_q7) == 51U);
static_assert(offsetof(lmnk_boundary_pulse_t, reserved) == 52U);

static_assert(sizeof(lmnk_space_topology_t) == 216U);
static_assert(sizeof(lmnk_kernel_state_t) == 20U);
static_assert(sizeof(lmnk_kernel_policy_t) == 52U);
static_assert(offsetof(lmnk_kernel_policy_t, contact_lens) == 16U);
static_assert(offsetof(lmnk_kernel_policy_t, seam_policy) == 32U);
static_assert(sizeof(lmnk_kernel_step_params_t) == 280U);
static_assert(offsetof(lmnk_kernel_step_params_t, observations) == 12U);
static_assert(offsetof(lmnk_kernel_step_params_t, load_sample_q15) == 268U);
static_assert(sizeof(lmnk_kernel_step_decision_t) == 32U);
static_assert(offsetof(lmnk_kernel_step_decision_t, resolved_port_mask) == 4U);
static_assert(offsetof(lmnk_kernel_step_decision_t, lane_weights_q7) == 12U);
static_assert(offsetof(lmnk_kernel_step_decision_t, primary_lane) == 20U);
static_assert(offsetof(lmnk_kernel_step_decision_t, decision_flags) == 24U);
static_assert(offsetof(lmnk_kernel_step_decision_t, action_clearance_count) == 29U);
static_assert(offsetof(lmnk_kernel_step_decision_t, commit_clearance_count) == 30U);
static_assert(offsetof(lmnk_kernel_step_decision_t, reserved) == 31U);
static_assert(offsetof(lmnk_cut_face_raw_t, channel_id) == 0U);
static_assert(offsetof(lmnk_cut_face_raw_t, temporal_kind) == 15U);
static_assert(offsetof(lmnk_seam_match_info_t, left_channel) == 0U);
static_assert(offsetof(lmnk_seam_match_info_t, right_channel) == 2U);
static_assert(offsetof(lmnk_seam_match_info_t, match_flags) == 11U);

static_assert(sizeof(lmnk_composed_vector64_t) == 192U && alignof(lmnk_composed_vector64_t) == 64U);
static_assert(offsetof(lmnk_composed_vector64_t, q7) == 0U);
static_assert(offsetof(lmnk_composed_vector64_t, q15) == 64U);
static_assert(sizeof(lmnk_compose_slots_params_t) == 32U);

static_assert(sizeof(lmnk_trace_bank_t) == 256U);
static_assert(sizeof(lmnk_trace_bank_step_params_t) == 32U);
static_assert(sizeof(lmnk_trace_bank_step_result_t) == 24U);
static_assert(sizeof(lmnk_bound_bank_t) == 132U);
static_assert(sizeof(lmnk_bound_bank_observe_params_t) == 96U);
static_assert(sizeof(lmnk_bound_summary_t) == 8U);
static_assert(sizeof(lmnk_horizon_slot_t) == 32U);
static_assert(sizeof(lmnk_horizon_map_t) == 512U);
static_assert(sizeof(lmnk_horizon_map_step_params_t) == 52U);
static_assert(sizeof(lmnk_horizon_map_step_result_t) == 32U);
static_assert(sizeof(lmnk_container_write_params_t) == 24U);
static_assert(sizeof(lmnk_container_verify_report_t) == 64U);

namespace {

void require(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL at %s:%d: %s\n", __FILE__, line, expr);
        std::exit(1);
    }
}

#define LMNK_CHECK(expr) require((expr), #expr, __LINE__)

void test_handshake() {
    LMNK_CHECK(lmnk_abi_version_hex() == LMNK_ABI_VERSION_HEX);
    LMNK_CHECK(std::strcmp(lmnk_abi_version_string(), LMNK_ABI_VERSION_STRING) == 0);
    LMNK_CHECK(std::strcmp(lmnk_status_to_string(LMNK_OK), "LMNK_OK") == 0);
    LMNK_CHECK(std::strcmp(lmnk_status_to_string(LMNK_ERR_STRUCT_SIZE), "LMNK_ERR_STRUCT_SIZE") ==
               0);

    lmnk_abi_info_t info{};
    info.struct_size = static_cast<uint32_t>(sizeof(info));
    LMNK_CHECK(lmnk_abi_info(&info) == LMNK_OK);
    LMNK_CHECK(info.abi_version_hex == LMNK_ABI_VERSION_HEX);
    LMNK_CHECK((info.capability_flags & LMNK_CAP_ZERO_ALLOC_CORE) != 0ULL);
    LMNK_CHECK((info.capability_flags & LMNK_CAP_ZERO_FLOAT_KERNEL) != 0ULL);
    LMNK_CHECK((info.capability_flags & LMNK_CAP_CONTAINER_V07_BLAKE3) != 0ULL);
    LMNK_CHECK(info.container_magic == LMNK_CONTAINER_MAGIC);
    LMNK_CHECK(info.container_version_hex == LMNK_CONTAINER_VERSION_V07);
    LMNK_CHECK(info.size_port_observation == sizeof(lmnk_port_observation_t));
    LMNK_CHECK(info.size_boundary_pulse == sizeof(lmnk_boundary_pulse_t));
    LMNK_CHECK(info.size_space_topology == sizeof(lmnk_space_topology_t));
    LMNK_CHECK(info.size_kernel_state == sizeof(lmnk_kernel_state_t));
    LMNK_CHECK(info.size_composed_vector64 == sizeof(lmnk_composed_vector64_t));
    LMNK_CHECK(info.size_trace_bank == sizeof(lmnk_trace_bank_t));
    LMNK_CHECK(info.size_bound_bank == sizeof(lmnk_bound_bank_t));
    LMNK_CHECK(info.size_horizon_map == sizeof(lmnk_horizon_map_t));

    // Fail-closed NULL and bad struct_size checks.
    LMNK_CHECK(lmnk_abi_info(nullptr) == LMNK_ERR_NULL_POINTER);
    info.struct_size = 4U;
    LMNK_CHECK(lmnk_abi_info(&info) == LMNK_ERR_STRUCT_SIZE);
}

void test_spatial_kernel() {
    lmnk_space_topology_t topo{};
    topo.flags = LMNK_TOPOLOGY_FLAG_ALLOW_BYPASS;
    topo.port_count = 3U;
    topo.valid_port_mask = 0x0007U;
    topo.pinned_port_mask = 0x0001U;
    topo.ports[0] = {static_cast<uint8_t>(LMNK_POLICY_TAG_PINNED_GUARD),
                     static_cast<uint8_t>(LMNK_RESTRICT_PINNED),
                     static_cast<uint8_t>(LMNK_PORT_ROLE_ANCHOR), 0U};
    topo.ports[1] = {static_cast<uint8_t>(LMNK_POLICY_TAG_SECRET), 0U, 0U, 0U};
    topo.ports[2] = {static_cast<uint8_t>(LMNK_POLICY_TAG_EGRESS_SINK), 0U, 0U, 0U};
    topo.lane_count = 2U;
    topo.lanes[0] = {
        0x0003U, 0x0001U, 95U, static_cast<uint8_t>(LMNK_LANE_FLAG_BYPASS_OK), {0U, 0U}};
    topo.lanes[1] = {
        0x0007U, 0x0001U, 80U, static_cast<uint8_t>(LMNK_LANE_FLAG_EGRESS_PATH), {0U, 0U}};
    topo.tag_clauses[0] = {static_cast<uint8_t>(LMNK_POLICY_TAG_TAINTED_EGRESS_TRIAD),
                           static_cast<uint8_t>(LMNK_POLICY_TAG_TAINTED_EGRESS_TRIAD)};

    LMNK_CHECK(lmnk_topology_validate(&topo) == LMNK_OK);

    lmnk_space_topology_t bad_topo = topo;
    bad_topo.lanes[0].port_mask = 0x0010U;
    LMNK_CHECK(lmnk_topology_validate(&bad_topo) == LMNK_ERR_TOPOLOGY_INVALID);

    lmnk_kernel_state_t state{};
    LMNK_CHECK(lmnk_kernel_state_init(8192U, 0U, &state) == LMNK_OK);
    LMNK_CHECK(lmnk_kernel_state_init(40000U, 0U, &state) == LMNK_ERR_INVALID_ARGUMENT);

    lmnk_kernel_policy_t policy{};
    policy.struct_size = static_cast<uint32_t>(sizeof(policy));
    policy.bound_spec = {24576U, 2048U, 3U, 8U, 32U, 0U};
    policy.resonance = {static_cast<uint8_t>(LMNK_KERNEL_MODE_STRICT), 2U, 16U, 0U};
    policy.contact_lens.channel_mask = static_cast<uint16_t>(LMNK_FULL_CHANNEL_MASK);
    policy.seam_policy.tag_clauses[0] = topo.tag_clauses[0];
    policy.step_budget_limit = 4U;
    policy.max_k = 4U;

    // 1. Calm interior step -> calm early return on lane 0.
    lmnk_kernel_step_params_t params{};
    params.struct_size = static_cast<uint32_t>(sizeof(params));
    params.scope = {0x0001U, 0x0001U, 0x0002U, 0U};
    params.load_sample_q15 = 8192U;
    params.observations[0].lacuna_code = static_cast<uint8_t>(LMNK_LACUNA_INTERIOR);
    params.observations[0].confidence_q7 = 100U;

    lmnk_boundary_pulse_t pulse{};
    lmnk_kernel_step_decision_t dec{};
    dec.struct_size = static_cast<uint32_t>(sizeof(dec));
    LMNK_CHECK(lmnk_kernel_step(&topo, &policy, &state, &params, &pulse, &dec) == LMNK_OK);
    LMNK_CHECK(pulse.epoch_id == 1U);
    LMNK_CHECK((dec.decision_flags & LMNK_DECISION_FLAG_EARLY_CALM_RETURN) != 0U);
    LMNK_CHECK((dec.decision_flags & LMNK_DECISION_FLAG_BYPASS_OK) != 0U);
    LMNK_CHECK((pulse.pulse_flags & LMNK_PULSE_FLAG_CALM_RETURN) != 0U);

    // 2. Untrusted exterior signal on secret + egress lane triggers TAINTED_EGRESS_TRIAD veto.
    params.scope = {0x0001U, 0x0003U, 0x0004U, 0U};
    params.lane_scores_q7[1] = 120U;
    params.observations[1].lacuna_code = static_cast<uint8_t>(LMNK_LACUNA_EXTERIOR);
    params.observations[1].policy_tag = static_cast<uint8_t>(LMNK_POLICY_TAG_UNTRUSTED_IN);
    params.observations[1].confidence_q7 = 96U;
    LMNK_CHECK(lmnk_kernel_step(&topo, &policy, &state, &params, &pulse, &dec) == LMNK_OK);
    LMNK_CHECK(pulse.epoch_id == 2U);
    LMNK_CHECK((pulse.selected_port_mask & 0x0004U) == 0U);
    LMNK_CHECK(dec.primary_lane == 0U);

    // 3. External fault latches fail-closed fault pulse (with NULL optional decision_out).
    params.external_fault = 1U;
    LMNK_CHECK(lmnk_kernel_step(&topo, &policy, &state, &params, &pulse, nullptr) == LMNK_OK);
    LMNK_CHECK((pulse.pulse_flags & LMNK_PULSE_FLAG_FAULT) != 0U);
    LMNK_CHECK(pulse.trigger_code == LMNK_PULSE_TRIGGER_FAULT);
}

void test_composer() {
    int8_t slots[LMNK_MAX_PORTS * LMNK_VECTOR_LEN]{};
    // Symmetric sanitization check: -128 sanitizes to -127, cancelling +127 identically.
    slots[0] = static_cast<int8_t>(-128);
    slots[LMNK_VECTOR_LEN] = 127;
    slots[1] = 60;
    slots[LMNK_VECTOR_LEN + 1] = 60;

    lmnk_compose_slots_params_t params{};
    params.struct_size = static_cast<uint32_t>(sizeof(params));
    params.weights_q7[0] = 64U;
    params.weights_q7[1] = 64U;
    params.slot_count = 2U;
    params.source_mask = 0x0003U;
    params.pull_mask = 0x0003U;
    params.global_scale_q7 = 128U;

    lmnk_composed_vector64_t out{};
    LMNK_CHECK(lmnk_compose_signed_slots_16x64(slots, sizeof(slots), &params, &out) == LMNK_OK);
    LMNK_CHECK(out.q7[0] == 0);
    LMNK_CHECK(out.q15[0] == 0);
    LMNK_CHECK(out.q7[1] == 60);

    // Overlapping pull & reject masks cancel identically to zero.
    params.reject_mask = 0x0003U;
    LMNK_CHECK(lmnk_compose_signed_slots_16x64(slots, sizeof(slots), &params, &out) == LMNK_OK);
    LMNK_CHECK(out.q7[1] == 0);
    LMNK_CHECK(out.q15[1] == 0);
}

void test_state_banks() {
    // 1. TraceBank<16>
    lmnk_trace_bank_t tbank{};
    lmnk_trace_bank_step_params_t tp{};
    lmnk_trace_bank_step_result_t tr{};
    tp.struct_size = static_cast<uint32_t>(sizeof(tp));
    tr.struct_size = static_cast<uint32_t>(sizeof(tr));

    tp.op = LMNK_TRACE_OP_INIT;
    LMNK_CHECK(lmnk_trace_bank_step(&tbank, &tp, &tr) == LMNK_OK);
    LMNK_CHECK(tr.active_count == 0U);

    tp.op = LMNK_TRACE_OP_DEPOSIT;
    tp.id = 10U;
    tp.locality_sig = 0xAABBCCDDU;
    tp.restrict_mask = static_cast<uint8_t>(LMNK_RESTRICT_PINNED);
    tp.amount_q7 = 60U;
    tp.floor_q7 = 40U;
    LMNK_CHECK(lmnk_trace_bank_step(&tbank, &tp, &tr) == LMNK_OK);
    LMNK_CHECK(tr.active_count == 1U && tr.pinned_count == 1U);

    tp.id = 20U;
    tp.locality_sig = 0x11223344U;
    tp.restrict_mask = 0U;
    tp.amount_q7 = 2U;
    tp.floor_q7 = 0U;
    LMNK_CHECK(lmnk_trace_bank_step(&tbank, &tp, &tr) == LMNK_OK);
    LMNK_CHECK(tr.active_count == 2U);

    tp = {};
    tp.struct_size = static_cast<uint32_t>(sizeof(tp));
    tp.op = LMNK_TRACE_OP_EVAPORATE;
    tp.decay_shift = 2U;
    LMNK_CHECK(lmnk_trace_bank_step(&tbank, &tp, &tr) == LMNK_OK);
    LMNK_CHECK(lmnk_trace_bank_step(&tbank, &tp, &tr) == LMNK_OK);
    LMNK_CHECK(tr.active_count == 1U && tr.reclaimed_count == 1U);

    tp = {};
    tp.struct_size = static_cast<uint32_t>(sizeof(tp));
    tp.op = LMNK_TRACE_OP_RECALL;
    tp.locality_sig = 0xAABB0000U;
    tp.sig_band_mask = LMNK_FULL_SIG_MASK;
    tp.threshold_q7 = 1U;
    tp.emit_cost_q7 = 30U;
    LMNK_CHECK(lmnk_trace_bank_step(&tbank, &tp, &tr) == LMNK_OK);
    LMNK_CHECK(tr.found == 1U && tr.id == 10U && tr.emitted_q7 == 60U && tr.matched_bands == 2U);

    // 2. BoundBank<3>
    lmnk_bound_bank_t bbank{};
    lmnk_bound_bank_observe_params_t bp{};
    lmnk_bound_summary_t bsum{};
    bp.struct_size = static_cast<uint32_t>(sizeof(bp));
    bp.op = LMNK_BOUND_OP_INIT;
    bp.axis_count = 3U;
    bp.specs[0] = {24000U, 2000U, 2U, 16U, 40U, 0U};
    bp.specs[1] = {20000U, 1000U, 2U, 16U, 40U, 0U};
    bp.specs[2] = {28000U, 2000U, 2U, 16U, 40U, 0U};
    bp.samples_q15[0] = 8000U;
    bp.samples_q15[1] = 8000U;
    bp.samples_q15[2] = 8000U;
    LMNK_CHECK(lmnk_bound_bank_observe(&bbank, &bp, &bsum) == LMNK_OK);
    LMNK_CHECK(bsum.min_headroom_q7 == LMNK_Q7_UNIT && bsum.permit_irreversible == 1U);

    bp.op = LMNK_BOUND_OP_OBSERVE;
    bp.samples_q15[0] = 10000U;
    bp.samples_q15[1] = 32768U;
    bp.samples_q15[2] = 10000U;
    LMNK_CHECK(lmnk_bound_bank_observe(&bbank, &bp, &bsum) == LMNK_OK);
    LMNK_CHECK(bsum.any_wall_or_fault == 1U && bsum.bottleneck_axis == 1U &&
               bsum.permit_irreversible == 0U);

    // 3. HorizonMap<16>
    lmnk_horizon_map_t hmap{};
    lmnk_horizon_map_step_params_t hp{};
    lmnk_horizon_map_step_result_t hr{};
    hp.struct_size = static_cast<uint32_t>(sizeof(hp));
    hr.struct_size = static_cast<uint32_t>(sizeof(hr));

    hp.op = LMNK_HORIZON_OP_INIT;
    LMNK_CHECK(lmnk_horizon_map_step(&hmap, &hp, &hr) == LMNK_OK);

    hp.op = LMNK_HORIZON_OP_RETAIN;
    hp.epoch_id = 10U;
    hp.face = {101U,
               static_cast<uint8_t>(LMNK_SEAM_POLARITY_PREDICTED),
               1U,
               {0x003CU, 0U, static_cast<uint8_t>(LMNK_MIN_OVERLAP_BITS), {0U, 0U, 0U}},
               static_cast<uint8_t>(LMNK_POLICY_TAG_UNTRUSTED_IN),
               static_cast<uint8_t>(LMNK_RESTRICT_EPHEMERAL),
               40U,
               0U,
               0xAABBCCDDU};
    LMNK_CHECK(lmnk_horizon_map_step(&hmap, &hp, &hr) == LMNK_OK);
    LMNK_CHECK(hr.retained == 1U && hr.active_count == 1U);

    hp.op = LMNK_HORIZON_OP_DECAY;
    hp.decay_shift = 2U;
    LMNK_CHECK(lmnk_horizon_map_step(&hmap, &hp, &hr) == LMNK_OK);
    LMNK_CHECK(hr.active_count == 1U && hr.reaped_count == 0U);

    hp.op = LMNK_HORIZON_OP_PROBE;
    hp.face = {202U,
               static_cast<uint8_t>(LMNK_SEAM_POLARITY_ACTUAL),
               0U,
               {0x003CU, 0U, static_cast<uint8_t>(LMNK_MIN_OVERLAP_BITS), {0U, 0U, 0U}},
               static_cast<uint8_t>(LMNK_POLICY_TAG_PINNED_GUARD),
               0U,
               100U,
               0U,
               0xAABBCCDDU};
    hp.seam_policy.tag_clauses[0] = {static_cast<uint8_t>(LMNK_POLICY_TAG_TAINTED_EGRESS_TRIAD),
                                     static_cast<uint8_t>(LMNK_POLICY_TAG_TAINTED_EGRESS_TRIAD)};
    LMNK_CHECK(lmnk_horizon_map_step(&hmap, &hp, &hr) == LMNK_OK);
    LMNK_CHECK(hr.found == 1U && hr.born_epoch == 10U && hr.active_count == 0U &&
               hr.match_info.overlap_mask == 0x003CU &&
               hr.match_info.link_energy_q7 == hr.remaining_energy_q7 &&
               hr.remaining_energy_q7 < 40U);
}

void test_container() {
    const uint8_t payload_state[20] = {1,  2,  3,  4,  5,  6,  7,  8,  9,  10,
                                       11, 12, 13, 14, 15, 16, 17, 18, 19, 20};
    const uint8_t payload_b3[32] = {0xAA, 0xBB, 0xCC, 0xDD, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12,
                                    13,   14,   15,   16,   1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};

    lmnk_section_input_t sections[2]{};
    sections[0] = {payload_state, sizeof(payload_state),
                   static_cast<uint16_t>(LMNK_SECTION_KERNEL_STATE), 0U, 0U};
    sections[1] = {payload_b3, sizeof(payload_b3),
                   static_cast<uint16_t>(LMNK_SECTION_BLAKE3_DIGEST), 0U, 0U};

    lmnk_container_write_params_t wp{};
    wp.struct_size = static_cast<uint32_t>(sizeof(wp));
    wp.container_flags = LMNK_CONTAINER_FLAG_SNAPSHOT | LMNK_CONTAINER_FLAG_IMMUTABLE;
    wp.topology_crc32 = 0x12345678U;
    wp.timestamp_epoch_sec = 1700000000ULL;

    // Small buffer returns LMNK_ERR_BUFFER_TOO_SMALL and reports exact required length.
    uint8_t tiny[32]{};
    size_t required = 0U;
    LMNK_CHECK(lmnk_container_write(&wp, sections, 2U, tiny, sizeof(tiny), &required) ==
               LMNK_ERR_BUFFER_TOO_SMALL);
    LMNK_CHECK(required >= 256U && (required % 64U) == 0U);

    uint8_t buf[512]{};
    size_t written = 0U;
    LMNK_CHECK(lmnk_container_write(&wp, sections, 2U, buf, sizeof(buf), &written) == LMNK_OK);
    LMNK_CHECK(written == required);

    lmnk_container_verify_report_t rep{};
    rep.struct_size = static_cast<uint32_t>(sizeof(rep));
    LMNK_CHECK(lmnk_container_verify(buf, written, &rep) == LMNK_OK);
    LMNK_CHECK(rep.version == LMNK_CONTAINER_VERSION_V07);
    LMNK_CHECK(rep.section_count == 2U);
    LMNK_CHECK(rep.total_size == written);

    lmnk_container_section_view_t view{};
    view.struct_size = static_cast<uint32_t>(sizeof(view));
    LMNK_CHECK(lmnk_container_find_section(buf, written,
                                           static_cast<uint16_t>(LMNK_SECTION_BLAKE3_DIGEST),
                                           &view) == LMNK_OK);
    LMNK_CHECK(view.payload_len == sizeof(payload_b3));
    LMNK_CHECK(std::memcmp(view.payload_ptr, payload_b3, sizeof(payload_b3)) == 0);

    // Absent section returns LMNK_ERR_NOT_FOUND.
    LMNK_CHECK(lmnk_container_find_section(buf, written,
                                           static_cast<uint16_t>(LMNK_SECTION_TRACE_BANK),
                                           &view) == LMNK_ERR_NOT_FOUND);
    LMNK_CHECK(view.payload_ptr == nullptr);

    // 1-bit tamper inside section payload is rejected via IEEE 802.3 CRC32.
    buf[128] ^= 0x01U;
    LMNK_CHECK(lmnk_container_verify(buf, written, &rep) == LMNK_ERR_CONTAINER_CORRUPTED);

    // LOCAL + PORTABLE_PACKAGE double hard-reject.
    wp.container_flags = LMNK_CONTAINER_FLAG_LOCAL | LMNK_CONTAINER_FLAG_PORTABLE_PACKAGE;
    LMNK_CHECK(lmnk_container_write(&wp, sections, 2U, buf, sizeof(buf), &written) ==
               LMNK_ERR_LOCAL_CONTAMINATION);
}

} // namespace

int main() {
    test_handshake();
    test_spatial_kernel();
    test_composer();
    test_state_banks();
    test_container();
    std::printf("All LiminiKa v0.8.0 C++20 C-ABI smoke tests passed (14 exports).\n");
    return 0;
}
