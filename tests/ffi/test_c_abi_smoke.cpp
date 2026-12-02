// name: tests/ffi/test_c_abi_smoke.cpp
// SPDX-License-Identifier: MIT OR Apache-2.0

#include "liminika/lmnk_config.h"
#include "liminika/lmnk_types.h"
#include "liminika/lmnk_abi.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>

namespace {

#define LMNK_TEST_CHECK(cond)                                                                \
    do {                                                                                     \
        if (!(cond)) {                                                                       \
            std::fprintf(stderr, "LMNK C-ABI smoke check failed at line %d: %s\n", __LINE__, \
                         #cond);                                                             \
            std::abort();                                                                    \
        }                                                                                    \
    } while (0)

void test_static_invariants() {
    static_assert(LMNK_ABI_VERSION_MAJOR == 0U);
    static_assert(LMNK_ABI_VERSION_MINOR == 6U);
    static_assert(LMNK_ABI_VERSION_PATCH == 0U);
    static_assert(LMNK_ABI_VERSION_HEX == 0x00000600U);
    static_assert(LMNK_ABI_COMPAT_MASK == 0xFFFFFF00U);
    static_assert(LMNK_ABI_COMPAT_VERSION_HEX == 0x00000600U);
    static_assert(LMNK_PHASE_ANCHOR_MAGIC == 0x524B4E4CU);
    static_assert(LMNK_PHASE_ANCHOR_VERSION == LMNK_ABI_VERSION_HEX);
    static_assert(LMNK_SPACE_MAP_MAGIC == 0x504D534CU);

    static_assert(sizeof(lmnk_arena_span_t) == 8U);
    static_assert(sizeof(lmnk_rank1_descriptor_t) == 32U);
    static_assert(alignof(lmnk_rank1_descriptor_t) == 32U);
    static_assert(offsetof(lmnk_rank1_descriptor_t, u_span) == 8U);
    static_assert(offsetof(lmnk_rank1_descriptor_t, v_span) == 16U);
    static_assert(offsetof(lmnk_rank1_descriptor_t, gain_offset) == 24U);
    static_assert(offsetof(lmnk_rank1_descriptor_t, scale_factor) == 28U);

    static_assert(sizeof(lmnk_config_t) == 64U);
    static_assert(alignof(lmnk_config_t) == 64U);
    static_assert(offsetof(lmnk_config_t, struct_size) == 0U);
    static_assert(offsetof(lmnk_config_t, head_dim) == 4U);
    static_assert(offsetof(lmnk_config_t, guard_hold_tokens) == 48U);
    static_assert(offsetof(lmnk_config_t, max_observe_stride) == 49U);
    static_assert(offsetof(lmnk_config_t, reserved) == 50U);

    static_assert(sizeof(lmnk_abi_info_t) == 64U);
    static_assert(offsetof(lmnk_abi_info_t, space_board_size) == 32U);
    static_assert(offsetof(lmnk_abi_info_t, space_map_size) == 36U);
    static_assert(offsetof(lmnk_abi_info_t, reserved) == 40U);
    static_assert(sizeof(lmnk_runtime_policy_t) == 64U);
    static_assert(offsetof(lmnk_runtime_policy_t, ema_resume_dwell_target) == 45U);
    static_assert(offsetof(lmnk_runtime_policy_t, envelope_min_baseline_pressure_q15) == 46U);
    static_assert(offsetof(lmnk_runtime_policy_t, envelope_max_baseline_pressure_q15) == 48U);
    static_assert(offsetof(lmnk_runtime_policy_t, envelope_pressure_ceiling_q15) == 50U);
    static_assert(offsetof(lmnk_runtime_policy_t, envelope_pressure_floor_q15) == 52U);
    static_assert(offsetof(lmnk_runtime_policy_t, envelope_ema_shift) == 54U);
    static_assert(offsetof(lmnk_runtime_policy_t, ego_config_flags) == 55U);
    static_assert(offsetof(lmnk_runtime_policy_t, ego_seed_hash) == 56U);
    static_assert(offsetof(lmnk_runtime_policy_t, ego_requested_scale_q7) == 60U);
    static_assert(offsetof(lmnk_runtime_policy_t, ego_repulse_center_q7) == 61U);
    static_assert(offsetof(lmnk_runtime_policy_t, ego_min_conflict_delta_q7) == 62U);
    static_assert(offsetof(lmnk_runtime_policy_t, reserved) == 63U);
    static_assert(LMNK_POLICY_FLAG_ENVELOPE == (1U << 2));
    static_assert(LMNK_POLICY_FLAG_EGO == (1U << 3));
    static_assert(LMNK_POLICY_KNOWN_FLAGS == 0x0FU);
    static_assert(LMNK_ENVELOPE_LOCK_EMA_PAUSED == (1U << 3));
    static_assert(LMNK_ENVELOPE_FLAG_EMA_INITIALIZED == (1U << 2));
    static_assert(LMNK_ENVELOPE_FLAG_EMA_PAUSED == (1U << 3));
    static_assert(LMNK_ENVELOPE_FLAG_KNOWN_MASK == 0x0FU);
    static_assert(sizeof(lmnk_turn_begin_params_t) == 16U);
    static_assert(sizeof(lmnk_decode_step_params_t) == 48U);
    static_assert(alignof(lmnk_decode_step_params_t) == 16U);
    static_assert(offsetof(lmnk_decode_step_params_t, flags) == 4U);
    static_assert(sizeof(lmnk_decode_step_report_t) == 64U);
    static_assert(sizeof(lmnk_runtime_state_view_t) == 64U);
    static_assert(offsetof(lmnk_runtime_state_view_t, envelope_contraction_q7) == 46U);
    static_assert(offsetof(lmnk_runtime_state_view_t, envelope_violation_epochs) == 48U);
    static_assert(offsetof(lmnk_runtime_state_view_t, envelope_baseline_pressure_q15) == 52U);
    static_assert(offsetof(lmnk_runtime_state_view_t, ego_tension_q7) == 56U);
    static_assert(offsetof(lmnk_runtime_state_view_t, effective_ego_scale_q7) == 57U);
    static_assert(offsetof(lmnk_runtime_state_view_t, ego_tension_state_code) == 58U);
    static_assert(offsetof(lmnk_runtime_state_view_t, last_pulse_trigger_code) == 59U);
    static_assert(offsetof(lmnk_runtime_state_view_t, last_pulse_flags) == 60U);
    static_assert(offsetof(lmnk_runtime_state_view_t, reserved) == 62U);
    static_assert(sizeof(lmnk_composed_phase_deltas_t) == 192U);
    static_assert(alignof(lmnk_composed_phase_deltas_t) == 64U);
    static_assert(offsetof(lmnk_composed_phase_deltas_t, q7) == 0U);
    static_assert(offsetof(lmnk_composed_phase_deltas_t, q15) == 64U);
    static_assert(offsetof(lmnk_compose_slots_params_t, weights_q7) == 16U);
    static_assert(offsetof(lmnk_compose_slots_params_t, slot_profiles) == 32U);
    static_assert(sizeof(lmnk_lacuna_eval_params_t) == 24U);
    static_assert(sizeof(lmnk_container_verify_report_t) == 40U);
    static_assert(sizeof(lmnk_system_pressure_reading_t) == 8U);
    static_assert(sizeof(lmnk_compute_dispatch_mask_t) == 40U);
    static_assert(sizeof(lmnk_spine_decode_input_t) == 32U);
    static_assert(sizeof(lmnk_space_node_desc_t) == 6U);
    static_assert(alignof(lmnk_space_node_desc_t) == 1U);
    static_assert(sizeof(lmnk_space_map_t) == 128U);
    static_assert(alignof(lmnk_space_map_t) == 64U);
    static_assert(offsetof(lmnk_space_map_t, nodes) == 32U);
    static_assert(sizeof(lmnk_boundary_pulse_t) == 64U);
    static_assert(alignof(lmnk_boundary_pulse_t) == 64U);
    static_assert(offsetof(lmnk_boundary_pulse_t, partition) == 32U);
    static_assert(offsetof(lmnk_boundary_pulse_t, pulse_flags) == 60U);
    static_assert(offsetof(lmnk_boundary_pulse_t, reserved) == 62U);
    static_assert(sizeof(lmnk_ego_symmetry_config_t) == 16U);
    static_assert(alignof(lmnk_ego_symmetry_config_t) == 16U);
    static_assert(offsetof(lmnk_ego_symmetry_config_t, reserved) == 10U);
    static_assert(sizeof(lmnk_composite_space_board_t) == 1152U);
    static_assert(alignof(lmnk_composite_space_board_t) == 64U);
    static_assert(offsetof(lmnk_composite_space_board_t, map) == 0U);
    static_assert(offsetof(lmnk_composite_space_board_t, pulses) == 128U);
    static_assert(sizeof(lmnk_envelope_bounds_t) == 32U);
    static_assert(alignof(lmnk_envelope_bounds_t) == 32U);
    static_assert(offsetof(lmnk_envelope_bounds_t, ema_shift) == 24U);
    static_assert(offsetof(lmnk_envelope_bounds_t, reserved) == 25U);
    static_assert(sizeof(lmnk_envelope_feedback_t) == 16U);
    static_assert(alignof(lmnk_envelope_feedback_t) == 16U);
    static_assert(offsetof(lmnk_envelope_feedback_t, contraction_q7) == 11U);
    static_assert(offsetof(lmnk_envelope_feedback_t, breach_mask) == 12U);
    static_assert(sizeof(lmnk_envelope_state_t) == 64U);
    static_assert(alignof(lmnk_envelope_state_t) == 64U);
    static_assert(offsetof(lmnk_envelope_state_t, baseline_pressure_q15) == 24U);
    static_assert(offsetof(lmnk_envelope_state_t, contraction_q7) == 33U);
    static_assert(offsetof(lmnk_envelope_state_t, reserved) == 37U);
    static_assert(sizeof(lmnk_envelope_step_params_t) == 128U);
    static_assert(alignof(lmnk_envelope_step_params_t) == 64U);
    static_assert(offsetof(lmnk_envelope_step_params_t, bounds) == 32U);
    static_assert(offsetof(lmnk_envelope_step_params_t, pulse) == 64U);
    static_assert(sizeof(lmnk_boundary_emit_params_t) == 16U);
    static_assert(alignof(lmnk_boundary_emit_params_t) == 4U);
    static_assert(sizeof(lmnk_space_observation_params_t) == 32U);
    static_assert(alignof(lmnk_space_observation_params_t) == 4U);
    static_assert(offsetof(lmnk_space_observation_params_t, slot_idx) == 12U);
    static_assert(offsetof(lmnk_space_observation_params_t, reserved) == 19U);
    static_assert(sizeof(lmnk_space_board_step_params_t) == 96U);
    static_assert(alignof(lmnk_space_board_step_params_t) == 32U);
    static_assert(offsetof(lmnk_space_board_step_params_t, bounds) == 32U);
    static_assert(offsetof(lmnk_space_board_step_params_t, ego_config) == 64U);
    static_assert(offsetof(lmnk_space_board_step_params_t, reserved2) == 80U);
    static_assert(LMNK_ERR_SPACE_MAP_INVALID == -100);
    static_assert(LMNK_ERR_EGRESS_BLOCKED == -101);
    static_assert(LMNK_ERR_LOCAL_CONTAMINATION == -102);
    static_assert(LMNK_ERR_EPHEMERAL_PERSIST_DENIED == -103);

    static_assert(sizeof(lmnk_pointer_trail_t) == 128U);
    static_assert(alignof(lmnk_pointer_trail_t) == 64U);
    static_assert(sizeof(lmnk_gateway_frame_t) == 128U);
    static_assert(offsetof(lmnk_gateway_frame_t, root_cause_code) == 48U);
    static_assert(sizeof(lmnk_causal_report_t) == 16U);
    static_assert(offsetof(lmnk_causal_report_t, root_cause_code) == 12U);
    static_assert(sizeof(lmnk_phase_anchor_record_t) == 128U);
    static_assert(offsetof(lmnk_phase_anchor_record_t, root_cause_code) == 59U);
    static_assert(offsetof(lmnk_topology_snapshot_t, spawned_anchors) == 31U);
    static_assert(sizeof(lmnk_lacuna_partition_t) == 16U);
    static_assert(LMNK_ERR_TOPOLOGY_MISMATCH == -52);
    static_assert(LMNK_ATTRIBUTION_TAG(LMNK_PRIMITIVE_LIMINAL, LMNK_DRIVER_SYSTEM) == 0U);
    static_assert(LMNK_ATTRIBUTION_TAG(LMNK_PRIMITIVE_STIGMERGY, LMNK_DRIVER_SYSTEM) == 1U);
    static_assert(LMNK_ATTRIBUTION_TAG(LMNK_PRIMITIVE_LIMINAL, LMNK_DRIVER_EGO) == 2U);
    static_assert(LMNK_ATTRIBUTION_TAG(LMNK_PRIMITIVE_STIGMERGY, LMNK_DRIVER_EGO) == 3U);
    static_assert(LMNK_ATTRIBUTION_TAG(LMNK_PRIMITIVE_LIMINAL, LMNK_DRIVER_ENVELOPE) == 4U);
    static_assert(LMNK_ATTRIBUTION_TAG(LMNK_PRIMITIVE_STIGMERGY, LMNK_DRIVER_ENVELOPE) == 5U);
    static_assert(LMNK_DAG_FLAG_UNIDIRECTIONAL_LIMINAL_ROOT == (1U << 0));
    static_assert(LMNK_DAG_FLAG_THREE_DRIVERS_ISOLATED == (1U << 4));
    static_assert((LMNK_TOPOLOGY_DAG_FLAGS_CANONICAL & LMNK_DAG_FLAG_UNIDIRECTIONAL_LIMINAL_ROOT) !=
                  0U);
    static_assert((LMNK_TOPOLOGY_DAG_FLAGS_CANONICAL & LMNK_DAG_FLAG_THREE_DRIVERS_ISOLATED) != 0U);
}

void test_handshake_config_and_inline_tagged_ptr() {
    LMNK_TEST_CHECK(lmnk_abi_version_hex() == LMNK_ABI_VERSION_HEX);

    const char* version_str = lmnk_abi_version_string();
    LMNK_TEST_CHECK(version_str != nullptr);
    LMNK_TEST_CHECK(std::strcmp(version_str, LMNK_ABI_VERSION_STRING) == 0);
    LMNK_TEST_CHECK(std::strcmp(version_str, "0.6.0") == 0);

    const char* ok_str = lmnk_status_to_string(LMNK_OK);
    LMNK_TEST_CHECK(ok_str != nullptr);
    LMNK_TEST_CHECK(std::strcmp(ok_str, "LMNK_OK") == 0);

    // Guard 1: fail-closed struct_size validation on lmnk_abi_info
    lmnk_abi_info_t bad_info{};
    LMNK_TEST_CHECK(lmnk_abi_info(&bad_info) == LMNK_ERR_INVALID_ARGUMENT);
    bad_info.struct_size = UINT32_MAX;
    LMNK_TEST_CHECK(lmnk_abi_info(&bad_info) == LMNK_ERR_INVALID_ARGUMENT);

    lmnk_abi_info_t info{};
    info.struct_size = static_cast<uint32_t>(sizeof(info));
    LMNK_TEST_CHECK(lmnk_abi_info(&info) == LMNK_OK);
    LMNK_TEST_CHECK(info.abi_version_hex == LMNK_ABI_VERSION_HEX);
    LMNK_TEST_CHECK(info.context_size == 4224U);
    LMNK_TEST_CHECK(info.context_align == 64U);
    LMNK_TEST_CHECK(info.snapshot_max_bytes == 640U);
    LMNK_TEST_CHECK(info.space_board_size == 1152U);
    LMNK_TEST_CHECK(info.space_map_size == 128U);
    LMNK_TEST_CHECK(info.topology_crc32 != 0U);
    LMNK_TEST_CHECK((info.capability_flags & LMNK_CAP_SWAR_BASELINE) != 0ULL);
    LMNK_TEST_CHECK((info.capability_flags & LMNK_CAP_ZERO_ALLOC_CORE) != 0ULL);
    LMNK_TEST_CHECK((info.capability_flags & LMNK_CAP_INPLACE_CONTEXT_INIT) != 0ULL);

    lmnk_config_t cfg{};
    LMNK_TEST_CHECK(lmnk_config_init_default(&cfg) == LMNK_OK);
    LMNK_TEST_CHECK(cfg.struct_size == sizeof(lmnk_config_t));
    LMNK_TEST_CHECK(lmnk_config_validate(&cfg) == LMNK_OK);

    lmnk_config_t bad_cfg = cfg;
    bad_cfg.struct_size = 0U;
    LMNK_TEST_CHECK(lmnk_config_validate(&bad_cfg) == LMNK_ERR_INVALID_ARGUMENT);
    bad_cfg = cfg;
    bad_cfg.head_dim = 0U;
    LMNK_TEST_CHECK(lmnk_config_validate(&bad_cfg) == LMNK_ERR_INVALID_ARGUMENT);

    // Header-only static inline tagged-pointer bit-packers
    const uint64_t packed = lmnk_tagged_ptr_pack(0x0000123456789AB0ULL, 0xA5U, -17);
    LMNK_TEST_CHECK(lmnk_tagged_ptr_unpack_addr(packed) == 0x0000123456789AB0ULL);
    LMNK_TEST_CHECK(lmnk_tagged_ptr_unpack_tag(packed) == 0xA5U);
    LMNK_TEST_CHECK(lmnk_tagged_ptr_unpack_phase(packed) == -17);

    const uint64_t act = lmnk_tagged_ptr_pack_action(
        0x0000123456789AB0ULL, LMNK_ATTRACTOR_SLOT_KNOWLEDGE,
        static_cast<uint8_t>(LMNK_ACTION_MODE_PHASE_STEER | LMNK_ACTION_MODE_SUBHEAD_ROUTE), 24);
    LMNK_TEST_CHECK(lmnk_tagged_ptr_unpack_addr(act) == 0x0000123456789AB0ULL);
    LMNK_TEST_CHECK(lmnk_tagged_ptr_unpack_attractor_slot(act) == LMNK_ATTRACTOR_SLOT_KNOWLEDGE);
    LMNK_TEST_CHECK(
        lmnk_tagged_ptr_unpack_action_mode(act) ==
        static_cast<uint8_t>(LMNK_ACTION_MODE_PHASE_STEER | LMNK_ACTION_MODE_SUBHEAD_ROUTE));
    LMNK_TEST_CHECK(lmnk_tagged_ptr_unpack_phase(act) == 24);
}

uint32_t test_crc32_ieee(const uint8_t* data, size_t len) {
    uint32_t crc = 0xFFFFFFFFU;
    for (size_t i = 0; i < len; ++i) {
        crc ^= static_cast<uint32_t>(data[i]);
        for (int b = 0; b < 8; ++b) {
            const uint32_t mask = static_cast<uint32_t>(-static_cast<int32_t>(crc & 1U));
            crc = (crc >> 1) ^ (0xEDB88320U & mask);
        }
    }
    return ~crc;
}

void test_context_lifecycle_policy_decode_and_snapshot() {
    lmnk_abi_info_t info{};
    info.struct_size = static_cast<uint32_t>(sizeof(info));
    LMNK_TEST_CHECK(lmnk_abi_info(&info) == LMNK_OK);

    lmnk_config_t cfg{};
    LMNK_TEST_CHECK(lmnk_config_init_default(&cfg) == LMNK_OK);

    // 1. Boxed lifecycle + policy + turn + decode + abstracted state view + serialize/deserialize
    lmnk_context_handle_t ctx = nullptr;
    LMNK_TEST_CHECK(lmnk_context_create(&cfg, &ctx) == LMNK_OK);
    LMNK_TEST_CHECK(ctx != nullptr);
    LMNK_TEST_CHECK(lmnk_context_deinit_in_place(ctx) == LMNK_ERR_INVALID_STATE);

    lmnk_runtime_policy_t pol{};
    pol.struct_size = static_cast<uint32_t>(sizeof(pol));
    pol.flags = LMNK_POLICY_FLAG_SPINE | LMNK_POLICY_FLAG_COMPUTE_POOL;
    pol.baseline_pinned_compute_mask = 0x0081ULL;
    pol.active_compute_mask = 0x0000FFFFULL;
    pol.repulsion_compute_mask = 0x00000004ULL;
    pol.reversible_compute_mask = 0x0000FFFCULL;
    pol.baseline_pressure_q15 = 8000U;
    pol.guard_hold_tokens = 3U;
    pol.max_observe_stride = 4U;
    pol.pre_bypass_enabled = 1U;
    LMNK_TEST_CHECK(lmnk_context_configure_policy(ctx, &pol) == LMNK_OK);

    // Partial + full LMNK_POLICY_FLAG_ENVELOPE configuration and fail-closed rejection
    lmnk_runtime_policy_t env_pol{};
    env_pol.struct_size = static_cast<uint32_t>(sizeof(env_pol));
    env_pol.flags = LMNK_POLICY_FLAG_ENVELOPE;
    env_pol.ema_resume_dwell_target = 3U;
    env_pol.envelope_ema_shift = 2U;
    LMNK_TEST_CHECK(lmnk_context_configure_policy(ctx, &env_pol) == LMNK_OK);

    env_pol.envelope_min_baseline_pressure_q15 = 4000U;
    env_pol.envelope_max_baseline_pressure_q15 = 24000U;
    env_pol.envelope_pressure_ceiling_q15 = 26000U;
    env_pol.envelope_pressure_floor_q15 = 0U;
    LMNK_TEST_CHECK(lmnk_context_configure_policy(ctx, &env_pol) == LMNK_OK);

    lmnk_runtime_policy_t bad_env_pol{};
    bad_env_pol.struct_size = static_cast<uint32_t>(sizeof(bad_env_pol));
    bad_env_pol.flags = LMNK_POLICY_FLAG_ENVELOPE;
    bad_env_pol.envelope_ema_shift = 8U;
    LMNK_TEST_CHECK(lmnk_context_configure_policy(ctx, &bad_env_pol) == LMNK_ERR_INVALID_ARGUMENT);
    bad_env_pol = lmnk_runtime_policy_t{};
    bad_env_pol.struct_size = static_cast<uint32_t>(sizeof(bad_env_pol));
    bad_env_pol.flags = LMNK_POLICY_FLAG_ENVELOPE;
    bad_env_pol.envelope_pressure_ceiling_q15 = 0U;
    bad_env_pol.envelope_pressure_floor_q15 = 4000U;
    LMNK_TEST_CHECK(lmnk_context_configure_policy(ctx, &bad_env_pol) == LMNK_ERR_INVALID_ARGUMENT);

    lmnk_runtime_state_view_t state{};
    state.struct_size = static_cast<uint32_t>(sizeof(state));
    LMNK_TEST_CHECK(lmnk_context_get_state(ctx, &state) == LMNK_OK);
    LMNK_TEST_CHECK((state.baseline_pinned_compute_mask & 0x0081ULL) == 0x0081ULL);
    LMNK_TEST_CHECK(
        (state.baseline_pinned_compute_mask & LMNK_HOST_IMMUTABLE_PINNED_COMPUTE_MASK) != 0ULL);
    LMNK_TEST_CHECK(state.active_compute_mask == 0x0000FFFFULL);
    LMNK_TEST_CHECK(state.guard_hold_tokens == 3U);
    LMNK_TEST_CHECK(state.max_observe_stride == 4U);
    LMNK_TEST_CHECK(state.envelope_contraction_q7 == 128U);
    LMNK_TEST_CHECK(state.envelope_breach_mask == LMNK_ENVELOPE_BREACH_NONE);
    LMNK_TEST_CHECK(state.envelope_violation_epochs == 0U);

    // Emit BoundaryPulse (#27) + fail-closed checks
    lmnk_boundary_emit_params_t emit_in{};
    emit_in.struct_size = static_cast<uint32_t>(sizeof(emit_in));
    emit_in.flags = 0U;
    emit_in.pressure_q15 = 9000U;
    emit_in.chatter_q7 = 16U;
    emit_in.epoch_id = 11U;
    alignas(64) lmnk_boundary_pulse_t emitted_pulse{};
    LMNK_TEST_CHECK(lmnk_context_emit_boundary_pulse(ctx, &emit_in, &emitted_pulse) == LMNK_OK);
    LMNK_TEST_CHECK(emitted_pulse.pressure_q15 == 9000U);
    LMNK_TEST_CHECK(emitted_pulse.chatter_q7 == 16U);
    LMNK_TEST_CHECK(emitted_pulse.epoch_id == 11U);
    LMNK_TEST_CHECK((emitted_pulse.pulse_flags & LMNK_PULSE_FLAG_OBSERVED) != 0U);

    lmnk_boundary_emit_params_t bad_emit = emit_in;
    bad_emit.flags = (1U << 0);
    LMNK_TEST_CHECK(lmnk_context_emit_boundary_pulse(ctx, &bad_emit, &emitted_pulse) ==
                    LMNK_ERR_INVALID_ARGUMENT);
    bad_emit = emit_in;
    bad_emit.struct_size = 0U;
    LMNK_TEST_CHECK(lmnk_context_emit_boundary_pulse(ctx, &bad_emit, &emitted_pulse) ==
                    LMNK_ERR_INVALID_ARGUMENT);

    // Tier-1 standalone Envelope step (#26): DEFAULT_BOUNDS zero-init, EMA seed/convergence,
    // breach pause, calm recovery & dwell resume, and fail-closed checks
    alignas(64) lmnk_envelope_state_t env_state{};
    env_state.contraction_q7 = 128U;
    env_state.baseline_pinned_compute_mask = LMNK_HOST_IMMUTABLE_PINNED_COMPUTE_MASK;
    env_state.pinned_compute_mask = LMNK_HOST_IMMUTABLE_PINNED_COMPUTE_MASK;
    alignas(64) lmnk_envelope_step_params_t env_in{};
    env_in.struct_size = static_cast<uint32_t>(sizeof(env_in));
    env_in.flags =
        LMNK_ENVELOPE_STEP_FLAG_DEFAULT_BOUNDS | LMNK_ENVELOPE_STEP_FLAG_IRREVERSIBLE_INTENT;
    env_in.pulse = emitted_pulse;
    alignas(16) lmnk_envelope_feedback_t env_fb{};
    LMNK_TEST_CHECK(lmnk_envelope_step(&env_state, &env_in, &env_fb) == LMNK_OK);
    LMNK_TEST_CHECK(env_fb.contraction_q7 == 128U);
    LMNK_TEST_CHECK(env_fb.breach_mask == LMNK_ENVELOPE_BREACH_NONE);
    LMNK_TEST_CHECK((env_fb.lock_flags & LMNK_ENVELOPE_LOCK_IRREVERSIBLE) != 0U);
    LMNK_TEST_CHECK(env_state.baseline_pressure_q15 == 9000U);
    LMNK_TEST_CHECK((env_state.envelope_flags & LMNK_ENVELOPE_FLAG_EMA_INITIALIZED) != 0U);
    LMNK_TEST_CHECK((env_fb.lock_flags & LMNK_ENVELOPE_LOCK_EMA_PAUSED) == 0U);

    // Calm observed step shifts EMA smoothly upward
    env_in.flags = LMNK_ENVELOPE_STEP_FLAG_DEFAULT_BOUNDS;
    env_in.pulse.pressure_q15 = 13000U;
    env_in.pulse.epoch_id = 12U;
    LMNK_TEST_CHECK(lmnk_envelope_step(&env_state, &env_in, &env_fb) == LMNK_OK);
    LMNK_TEST_CHECK(env_state.baseline_pressure_q15 == 9250U);

    // Pressure breach contracts aperture, pauses EMA, and freezes baseline
    env_in.pulse.pressure_q15 = 31000U;
    env_in.pulse.epoch_id = 13U;
    LMNK_TEST_CHECK(lmnk_envelope_step(&env_state, &env_in, &env_fb) == LMNK_OK);
    LMNK_TEST_CHECK(env_fb.contraction_q7 < 128U);
    LMNK_TEST_CHECK((env_fb.breach_mask & LMNK_ENVELOPE_BREACH_PRESSURE) != 0U);
    LMNK_TEST_CHECK((env_fb.lock_flags & LMNK_ENVELOPE_LOCK_EMA_PAUSED) != 0U);
    LMNK_TEST_CHECK(env_state.baseline_pressure_q15 == 9250U);
    LMNK_TEST_CHECK(env_state.ema_resume_dwell == 0U);
    LMNK_TEST_CHECK(env_state.violation_epochs == 1U);
    LMNK_TEST_CHECK(
        (env_fb.effective_pinned_compute_mask & LMNK_HOST_IMMUTABLE_PINNED_COMPUTE_MASK) != 0ULL);
    const uint8_t contracted = env_fb.contraction_q7;

    // Calm step monotonically recovers contraction while holding EMA paused until dwell == 4
    env_in.pulse.pressure_q15 = 8000U;
    env_in.pulse.chatter_q7 = 4U;
    env_in.pulse.epoch_id = 14U;
    LMNK_TEST_CHECK(lmnk_envelope_step(&env_state, &env_in, &env_fb) == LMNK_OK);
    LMNK_TEST_CHECK(env_fb.contraction_q7 > contracted);
    LMNK_TEST_CHECK(env_fb.breach_mask == LMNK_ENVELOPE_BREACH_NONE);
    LMNK_TEST_CHECK((env_fb.lock_flags & LMNK_ENVELOPE_LOCK_EMA_PAUSED) != 0U);
    LMNK_TEST_CHECK(env_state.baseline_pressure_q15 == 9250U);

    // Fail-closed checks on #26: all-zero bounds, ema_shift > 7, bad flags, bad struct_size
    alignas(64) lmnk_envelope_step_params_t bad_env = env_in;
    bad_env.flags = 0U; // all-zero bounds invalid when DEFAULT_BOUNDS is clear
    LMNK_TEST_CHECK(lmnk_envelope_step(&env_state, &bad_env, &env_fb) == LMNK_ERR_INVALID_ARGUMENT);
    bad_env.bounds.pressure_ceiling_q15 = 20000U;
    bad_env.bounds.ema_shift = 8U;
    LMNK_TEST_CHECK(lmnk_envelope_step(&env_state, &bad_env, &env_fb) == LMNK_ERR_INVALID_ARGUMENT);
    bad_env = env_in;
    bad_env.flags = 0U;
    bad_env.bounds.pressure_floor_q15 = 32000U;
    bad_env.bounds.pressure_ceiling_q15 = 1000U;
    LMNK_TEST_CHECK(lmnk_envelope_step(&env_state, &bad_env, &env_fb) == LMNK_ERR_INVALID_ARGUMENT);
    bad_env = env_in;
    bad_env.flags = (1U << 5);
    LMNK_TEST_CHECK(lmnk_envelope_step(&env_state, &bad_env, &env_fb) == LMNK_ERR_INVALID_ARGUMENT);
    bad_env = env_in;
    bad_env.struct_size = 0U;
    LMNK_TEST_CHECK(lmnk_envelope_step(&env_state, &bad_env, &env_fb) == LMNK_ERR_INVALID_ARGUMENT);

    lmnk_turn_begin_params_t turn{};
    turn.struct_size = static_cast<uint32_t>(sizeof(turn));
    LMNK_TEST_CHECK(lmnk_context_begin_turn(ctx, &turn) == LMNK_OK);

    alignas(16) lmnk_decode_step_params_t step_in{};
    step_in.struct_size = static_cast<uint32_t>(sizeof(step_in));
    step_in.flags = 0U;
    step_in.decode_input.pressure.frame_time_pressure_q15 = 8192U;
    step_in.decode_input.observed_exit_entropy_q15 = 9830U;
    step_in.decode_input.exit_entropy_lacuna_code = LMNK_LACUNA_SELF_REF;
    step_in.decode_input.boundary_sensitivity_q7 = 8U;
    step_in.decode_input.min_calm_dwell = 2U;
    step_in.decode_input.flags = LMNK_SPINE_DECODE_INPUT_FLAG_GREEDY_SAMPLING |
                                 LMNK_SPINE_DECODE_INPUT_FLAG_PRE_BYPASS_ENABLED |
                                 LMNK_SPINE_DECODE_INPUT_FLAG_REWARD_OVERRIDE;
    step_in.decode_input.exit_reward_override_q7 = 200U;

    lmnk_decode_step_report_t step_rep{};
    step_rep.struct_size = static_cast<uint32_t>(sizeof(step_rep));
    // Unknown decode flags rejected fail-closed
    alignas(16) lmnk_decode_step_params_t bad_step = step_in;
    bad_step.flags = (1U << 3);
    LMNK_TEST_CHECK(lmnk_context_step_decode(ctx, &bad_step, &step_rep) ==
                    LMNK_ERR_INVALID_ARGUMENT);
    // Valid external guard flag accepted and seeds live EnvelopeState baseline_pressure_q15
    step_in.flags = LMNK_DECODE_STEP_FLAG_EXTERNAL_GUARD;
    LMNK_TEST_CHECK(lmnk_context_step_decode(ctx, &step_in, &step_rep) == LMNK_OK);
    LMNK_TEST_CHECK((step_rep.dispatch.execute_mask & 0x0081ULL) == 0x0081ULL);
    LMNK_TEST_CHECK(step_rep.next_observe_mode == LMNK_SPINE_LOGITS_OBSERVE_FULL);
    LMNK_TEST_CHECK(lmnk_context_get_state(ctx, &state) == LMNK_OK);
    LMNK_TEST_CHECK(state.envelope_baseline_pressure_q15 == 9830U);
    LMNK_TEST_CHECK(state.envelope_ema_resume_dwell == 3U);
    LMNK_TEST_CHECK((state.envelope_lock_flags & LMNK_ENVELOPE_LOCK_EMA_PAUSED) == 0U);

    // Serialize -> Deserialize + topology mismatch check
    size_t required_bytes = 0U;
    LMNK_TEST_CHECK(lmnk_context_serialize(ctx, nullptr, &required_bytes) == LMNK_OK);
    LMNK_TEST_CHECK(required_bytes == info.snapshot_max_bytes);
    auto snap = std::make_unique<uint8_t[]>(required_bytes);
    size_t cap = required_bytes;
    LMNK_TEST_CHECK(lmnk_context_serialize(ctx, snap.get(), &cap) == LMNK_OK);

    lmnk_context_handle_t restored = nullptr;
    LMNK_TEST_CHECK(lmnk_context_deserialize(snap.get(), cap, &restored) == LMNK_OK);
    LMNK_TEST_CHECK(restored != nullptr);
    LMNK_TEST_CHECK(lmnk_context_reset(restored) == LMNK_OK);
    LMNK_TEST_CHECK(lmnk_context_destroy(restored) == LMNK_OK);

    snap[8] ^= 0x01U;
    const uint32_t crc = test_crc32_ieee(snap.get(), 60U);
    snap[60] = static_cast<uint8_t>(crc & 0xFFU);
    snap[61] = static_cast<uint8_t>((crc >> 8U) & 0xFFU);
    snap[62] = static_cast<uint8_t>((crc >> 16U) & 0xFFU);
    snap[63] = static_cast<uint8_t>((crc >> 24U) & 0xFFU);
    lmnk_context_handle_t bad_ctx = nullptr;
    LMNK_TEST_CHECK(lmnk_context_deserialize(snap.get(), cap, &bad_ctx) ==
                    LMNK_ERR_TOPOLOGY_MISMATCH);
    LMNK_TEST_CHECK(bad_ctx == nullptr);
    LMNK_TEST_CHECK(lmnk_context_destroy(ctx) == LMNK_OK);

    // 2. Zero-heap in-place lifecycle + zero-scrub
    const size_t ctx_size = static_cast<size_t>(info.context_size);
    const size_t ctx_align = static_cast<size_t>(info.context_align);
    const size_t backing_cap = ctx_size + ctx_align;
    auto backing = std::make_unique<uint8_t[]>(backing_cap);
    void* aligned_ptr = backing.get();
    size_t space = backing_cap;
    LMNK_TEST_CHECK(std::align(ctx_align, ctx_size, aligned_ptr, space) != nullptr);
    auto* ctx_bytes = static_cast<uint8_t*>(aligned_ptr);

    LMNK_TEST_CHECK(lmnk_context_init_in_place(&cfg, ctx_bytes, ctx_size - 1U) ==
                    LMNK_ERR_BUFFER_TOO_SMALL);
    LMNK_TEST_CHECK(lmnk_context_init_in_place(&cfg, ctx_bytes + 1U, ctx_size) ==
                    LMNK_ERR_ALIGNMENT);
    LMNK_TEST_CHECK(lmnk_context_init_in_place(&cfg, ctx_bytes, ctx_size) == LMNK_OK);

    auto in_place = reinterpret_cast<lmnk_context_handle_t>(ctx_bytes);
    LMNK_TEST_CHECK(lmnk_context_destroy(in_place) == LMNK_ERR_INVALID_STATE);
    LMNK_TEST_CHECK(lmnk_context_deinit_in_place(in_place) == LMNK_OK);
    for (size_t i = 0; i < ctx_size; ++i) {
        LMNK_TEST_CHECK(ctx_bytes[i] == 0U);
    }
    LMNK_TEST_CHECK(lmnk_context_deinit_in_place(in_place) == LMNK_ERR_INVALID_STATE);
}

void test_kernels_and_generic_container() {
    // 1. RoPE steer + Procrustes + num_tokens != 1 fail-closed
    alignas(32) float q_orig[8] = {1.0F, 0.25F, 0.5F, -0.5F, 1.0F, 0.25F, 0.5F, -0.5F};
    alignas(32) float q_work[8];
    std::memcpy(q_work, q_orig, sizeof(q_orig));
    alignas(16) const lmnk_q7_t deltas[2] = {16, -16};
    alignas(16) lmnk_q7_t recovered[2] = {0, 0};

    lmnk_rope_steer_params_t steer{};
    steer.struct_size = static_cast<uint32_t>(sizeof(steer));
    steer.head_dim = 4U;
    steer.rotary_dim = 4U;
    steer.num_heads = 2U;
    steer.rope_layout = LMNK_ROPE_LAYOUT_HALF_SPLIT;
    steer.max_rad = 0.12F;
    steer.num_tokens = 2U;
    steer.query_tensor = q_work;
    steer.phase_deltas = deltas;
    LMNK_TEST_CHECK(lmnk_rope_steer_q(&steer) == LMNK_ERR_NOT_IMPLEMENTED);

    steer.num_tokens = 1U;
    LMNK_TEST_CHECK(lmnk_rope_steer_q(&steer) == LMNK_OK);

    lmnk_rope_procrustes_params_t proc{};
    proc.struct_size = static_cast<uint32_t>(sizeof(proc));
    proc.head_dim = 4U;
    proc.rotary_dim = 4U;
    proc.num_heads = 2U;
    proc.rope_layout = LMNK_ROPE_LAYOUT_HALF_SPLIT;
    proc.num_tokens = 1U;
    proc.q_before = q_orig;
    proc.q_after = q_work;
    proc.q7_phase_out = recovered;
    LMNK_TEST_CHECK(lmnk_rope_procrustes_q7(&proc) == LMNK_OK);
    LMNK_TEST_CHECK(recovered[0] > 0 && recovered[1] < 0);

    // 2. Arena-indexed Rank-1 evaluation + overflow fail-closed
    const float arena[8] = {2.0F, 2.0F, 2.0F, 2.0F, 1.0F, 1.0F, 1.0F, 1.0F};
    alignas(32) lmnk_rank1_descriptor_t desc{};
    desc.layer_idx = 0U;
    desc.rank = 1U;
    desc.u_span.offset = 0U;
    desc.u_span.len = 4U;
    desc.v_span.offset = 4U;
    desc.v_span.len = 4U;
    desc.gain_offset = LMNK_RANK1_GAIN_UNUSED;
    desc.scale_factor = 1.0F;

    alignas(32) const float x_in[4] = {1.0F, 2.0F, 3.0F, 4.0F};
    alignas(32) float y_out[4] = {0.0F, 0.0F, 0.0F, 0.0F};
    lmnk_rank1_eval_params_t r1{};
    r1.struct_size = static_cast<uint32_t>(sizeof(r1));
    r1.dim_in = 4U;
    r1.dim_out = 4U;
    r1.arena_len = 8U;
    r1.num_tokens = 1U;
    r1.desc = &desc;
    r1.arena = arena;
    r1.x_in = x_in;
    r1.y_inout = y_out;
    LMNK_TEST_CHECK(lmnk_rank1_eval(&r1) == LMNK_OK);
    for (float v : y_out) {
        LMNK_TEST_CHECK(std::fabs(v - 20.0F) < 1.0e-4F);
    }

    // Overflowing ArenaSpan rejected fail-closed
    alignas(32) lmnk_rank1_descriptor_t bad_desc = desc;
    bad_desc.u_span.offset = UINT32_MAX - 1U;
    bad_desc.u_span.len = 4U;
    r1.desc = &bad_desc;
    LMNK_TEST_CHECK(lmnk_rank1_eval(&r1) == LMNK_ERR_INVALID_ARGUMENT);

    // 3. Gateway steer + Lacuna eval
    alignas(64) lmnk_pointer_trail_t trail{};
    alignas(64) lmnk_gateway_frame_t frame{};
    alignas(16) lmnk_causal_report_t report{};
    lmnk_gateway_steer_params_t gw{};
    gw.struct_size = static_cast<uint32_t>(sizeof(gw));
    gw.head_dim = 4U;
    gw.rotary_dim = 4U;
    gw.num_heads = 2U;
    gw.rope_layout = LMNK_ROPE_LAYOUT_INTERLEAVED;
    gw.unresolved_damping_u7 = 128U;
    gw.fact_energy = 2.0F;
    gw.persona_energy = 1.5F;
    gw.num_tokens = 1U;
    gw.query_tensor = q_work;
    gw.fact_phases = deltas;
    gw.persona_phases = deltas;
    gw.trail_inout = &trail;
    gw.frame_out = &frame;
    gw.report_out = &report;
    LMNK_TEST_CHECK(lmnk_gateway_steer(&gw) == LMNK_OK);
    LMNK_TEST_CHECK(trail.step_count == 1U);

    lmnk_lacuna_eval_params_t lac{};
    lac.struct_size = static_cast<uint32_t>(sizeof(lac));
    lac.self_ref_mask = 0x03U;
    lac.deadband_q7 = 40U;
    const uint8_t densities[8] = {80U, 72U, 0U, 0U, 92U, 88U, 0U, 0U};
    const uint8_t tols[8] = {10U, 10U, 10U, 10U, 10U, 10U, 10U, 10U};
    std::memcpy(lac.other_density_q7, densities, sizeof(densities));
    std::memcpy(lac.noise_tolerance_q7, tols, sizeof(tols));
    alignas(16) lmnk_lacuna_partition_t part{};
    LMNK_TEST_CHECK(lmnk_lacuna_partition_eval(&lac, &part) == LMNK_OK);
    LMNK_TEST_CHECK(part.self_ref_mask == 0x03U);
    LMNK_TEST_CHECK(part.exterior_mask == 0x30U);

    // 4. Generic container write / verify / find_section (including unaligned container read)
    const uint8_t custom_payload[16] = {1U, 2U,  3U,  4U,  5U,  6U,  7U,  8U,
                                        9U, 10U, 11U, 12U, 13U, 14U, 15U, 16U};
    lmnk_section_input_t sec{};
    sec.struct_size = static_cast<uint32_t>(sizeof(sec));
    sec.kind = LMNK_SECTION_RECALL_METADATA;
    sec.flags = 0U;
    sec.payload_len = static_cast<uint32_t>(sizeof(custom_payload));
    sec.payload = custom_payload;

    size_t req_len = 0U;
    lmnk_container_write_params_t wparams{};
    wparams.struct_size = static_cast<uint32_t>(sizeof(wparams));
    wparams.container_flags = LMNK_CONTAINER_FLAG_COMPILED_CACHE;
    wparams.timestamp_epoch_sec = 1774900000ULL;
    wparams.section_count = 1U;
    wparams.sections = &sec;
    wparams.written_bytes_out = &req_len;
    LMNK_TEST_CHECK(lmnk_container_write(&wparams) == LMNK_OK);
    LMNK_TEST_CHECK(req_len >= LMNK_CONTAINER_HEADER_BYTES + sizeof(custom_payload));

    auto container = std::make_unique<uint8_t[]>(req_len);
    size_t written = 0U;
    wparams.out_bytes = container.get();
    wparams.out_capacity = req_len;
    wparams.written_bytes_out = &written;
    LMNK_TEST_CHECK(lmnk_container_write(&wparams) == LMNK_OK);
    LMNK_TEST_CHECK(written == req_len);

    lmnk_container_verify_report_t vrep{};
    vrep.struct_size = static_cast<uint32_t>(sizeof(vrep));
    LMNK_TEST_CHECK(lmnk_container_verify(container.get(), written, &vrep) == LMNK_OK);
    LMNK_TEST_CHECK(vrep.abi_version == LMNK_ABI_VERSION_HEX);
    LMNK_TEST_CHECK(vrep.section_count == 1U);

    lmnk_container_section_view_t sview{};
    sview.struct_size = static_cast<uint32_t>(sizeof(sview));
    LMNK_TEST_CHECK(lmnk_container_find_section(container.get(), written,
                                                LMNK_SECTION_RECALL_METADATA, &sview) == LMNK_OK);
    LMNK_TEST_CHECK(sview.length == sizeof(custom_payload));
    LMNK_TEST_CHECK(sview.payload_ptr != nullptr);
    LMNK_TEST_CHECK(std::memcmp(sview.payload_ptr, custom_payload, sizeof(custom_payload)) == 0);

    lmnk_container_section_view_t missing{};
    missing.struct_size = static_cast<uint32_t>(sizeof(missing));
    LMNK_TEST_CHECK(lmnk_container_find_section(container.get(), written, LMNK_SECTION_BLOOM_FILTER,
                                                &missing) == LMNK_ERR_ANCHOR_NOT_FOUND);
}

void test_stamp_space_map_crc32(lmnk_space_map_t* map) {
    auto write_le32 = [](uint8_t* dst, uint32_t v) {
        dst[0] = static_cast<uint8_t>(v & 0xFFU);
        dst[1] = static_cast<uint8_t>((v >> 8U) & 0xFFU);
        dst[2] = static_cast<uint8_t>((v >> 16U) & 0xFFU);
        dst[3] = static_cast<uint8_t>((v >> 24U) & 0xFFU);
    };
    auto write_le16 = [](uint8_t* dst, uint16_t v) {
        dst[0] = static_cast<uint8_t>(v & 0xFFU);
        dst[1] = static_cast<uint8_t>((v >> 8U) & 0xFFU);
    };

    uint8_t pub_buf[19U + 16U * 6U]{};
    write_le32(pub_buf + 0U, map->magic);
    write_le32(pub_buf + 4U, map->abi_version);
    write_le32(pub_buf + 8U, map->core_topology_crc32);
    write_le32(pub_buf + 12U, map->parent_map_crc32);
    pub_buf[16U] = map->public_count;
    const uint16_t pub_mask = static_cast<uint16_t>(
        (map->public_count >= 16U) ? 0xFFFFU : ((1U << map->public_count) - 1U));
    write_le16(pub_buf + 17U, static_cast<uint16_t>(map->pinned_space_mask & pub_mask));
    size_t pos = 19U;
    for (uint8_t i = 0U; i < map->public_count; ++i) {
        pub_buf[pos++] = map->nodes[i].parent_idx_plus1;
        pub_buf[pos++] = map->nodes[i].depth;
        pub_buf[pos++] = map->nodes[i].kind_flags;
        pub_buf[pos++] = map->nodes[i].restrict_mask;
        pub_buf[pos++] = map->nodes[i].overlay_base_plus1;
        pub_buf[pos++] = map->nodes[i].initial_weight_q7;
    }
    const uint32_t pub_crc = test_crc32_ieee(pub_buf, pos);
    map->public_base_crc32 = (pub_crc == 0U) ? 1U : pub_crc;

    uint8_t act_buf[28U + 16U * 6U]{};
    write_le32(act_buf + 0U, map->magic);
    write_le32(act_buf + 4U, map->abi_version);
    write_le32(act_buf + 8U, map->core_topology_crc32);
    write_le32(act_buf + 12U, map->parent_map_crc32);
    write_le32(act_buf + 16U, map->public_base_crc32);
    act_buf[20U] = map->space_count;
    act_buf[21U] = map->public_count;
    act_buf[22U] = map->root_restrict_floor;
    act_buf[23U] = map->map_flags;
    write_le16(act_buf + 24U, map->pinned_space_mask);
    write_le16(act_buf + 26U, map->local_space_mask);
    pos = 28U;
    for (uint8_t i = 0U; i < map->space_count; ++i) {
        act_buf[pos++] = map->nodes[i].parent_idx_plus1;
        act_buf[pos++] = map->nodes[i].depth;
        act_buf[pos++] = map->nodes[i].kind_flags;
        act_buf[pos++] = map->nodes[i].restrict_mask;
        act_buf[pos++] = map->nodes[i].overlay_base_plus1;
        act_buf[pos++] = map->nodes[i].initial_weight_q7;
    }
    const uint32_t act_crc = test_crc32_ieee(act_buf, pos);
    map->active_map_crc32 = (act_crc == 0U) ? 1U : act_crc;
}

void test_composite_space_board_five_exports() {
    lmnk_abi_info_t info{};
    info.struct_size = static_cast<uint32_t>(sizeof(info));
    LMNK_TEST_CHECK(lmnk_abi_info(&info) == LMNK_OK);

    // 1. All-zero space map fails closed
    alignas(64) lmnk_space_map_t zero_map{};
    alignas(64) lmnk_composite_space_board_t board{};
    LMNK_TEST_CHECK(lmnk_space_map_verify(&zero_map) == LMNK_ERR_SPACE_MAP_INVALID);
    LMNK_TEST_CHECK(lmnk_space_board_init(&zero_map, &board) == LMNK_ERR_SPACE_MAP_INVALID);

    // 2. Construct and stamp a 4-slot composite space map (3 public + 1 local overlay)
    alignas(64) lmnk_space_map_t map{};
    map.magic = LMNK_SPACE_MAP_MAGIC;
    map.abi_version = LMNK_ABI_COMPAT_VERSION_HEX;
    map.core_topology_crc32 = info.topology_crc32;
    map.space_count = 4U;
    map.public_count = 3U;
    map.map_flags = LMNK_SPACE_MAP_FLAG_HAS_LOCAL_OVERLAY;
    map.pinned_space_mask = static_cast<uint16_t>(1U << 2U);
    map.local_space_mask = static_cast<uint16_t>(1U << 3U);

    map.nodes[0] = {0U,
                    0U,
                    static_cast<uint8_t>(LMNK_SPACE_KIND_COMPOSITE | LMNK_SPACE_KIND_SOURCE |
                                         LMNK_SPACE_KIND_SINK),
                    0U,
                    0U,
                    128U};
    map.nodes[1] = {1U, 1U, LMNK_SPACE_KIND_SOURCE, LMNK_SPACE_RESTRICT_IMMUTABLE, 0U, 128U};
    map.nodes[2] = {1U,
                    1U,
                    static_cast<uint8_t>(LMNK_SPACE_KIND_EXTERNAL_IO | LMNK_SPACE_KIND_SOURCE |
                                         LMNK_SPACE_KIND_SINK),
                    LMNK_SPACE_RESTRICT_PINNED,
                    0U,
                    128U};
    map.nodes[3] = {1U,
                    1U,
                    static_cast<uint8_t>(LMNK_SPACE_KIND_SOURCE | LMNK_SPACE_KIND_SINK |
                                         LMNK_SPACE_KIND_MUTABLE),
                    LMNK_SPACE_RESTRICT_PRIVATE_DEFAULT,
                    2U,
                    128U};
    test_stamp_space_map_crc32(&map);

    LMNK_TEST_CHECK(lmnk_space_map_verify(&map) == LMNK_OK);
    LMNK_TEST_CHECK(lmnk_space_board_init(&map, &board) == LMNK_OK);

    // 3. Step with Ego enabled on conflict (slot 1 immutable vs slot 2 pinned external_io)
    //    -> Envelope vetoes slot 2 into envelope_vetoed_mask.
    alignas(64) lmnk_envelope_state_t env{};
    env.contraction_q7 = 128U;
    env.baseline_pinned_compute_mask = LMNK_HOST_IMMUTABLE_PINNED_COMPUTE_MASK;
    env.pinned_compute_mask = LMNK_HOST_IMMUTABLE_PINNED_COMPUTE_MASK;

    alignas(32) lmnk_space_board_step_params_t step_p{};
    step_p.struct_size = static_cast<uint32_t>(sizeof(step_p));
    step_p.flags = LMNK_SPACE_STEP_FLAG_OBSERVED | LMNK_SPACE_STEP_FLAG_ENABLE_EGO |
                   LMNK_SPACE_STEP_FLAG_DEFAULT_BOUNDS;
    step_p.epoch_id = 1U;
    step_p.parent_slot = 0U;
    step_p.source_space_mask = static_cast<uint16_t>((1U << 1U) | (1U << 2U));
    step_p.pressure_q15 = 12000U;
    step_p.pressure_delta_q15 = 256;
    step_p.conflict_delta_q7 = 96U;
    step_p.eps_self_q7 = 12U;
    step_p.chatter_q7 = 8U;
    step_p.ego_config.ego_seed_hash = 0xA11CE505U;
    step_p.ego_config.requested_scale_q7 = 96U;
    step_p.ego_config.repulse_center_q7 = 64U;
    step_p.ego_config.min_conflict_delta_q7 = 1U;
    step_p.ego_config.config_flags = LMNK_EGO_SYMMETRY_FLAG_ENABLED;
    step_p.ego_config.immutable_bonus_q7 = 64U;
    step_p.ego_config.external_io_penalty_q7 = 48U;

    alignas(64) lmnk_boundary_pulse_t pulse_out{};
    LMNK_TEST_CHECK(lmnk_space_board_step(&board, &env, &step_p, &pulse_out) == LMNK_OK);
    LMNK_TEST_CHECK(pulse_out.pull_space_mask == static_cast<uint16_t>(1U << 1U));
    LMNK_TEST_CHECK(pulse_out.reject_space_mask == 0U);
    LMNK_TEST_CHECK(pulse_out.envelope_vetoed_mask == static_cast<uint16_t>(1U << 2U));
    LMNK_TEST_CHECK((pulse_out.pulse_flags & LMNK_PULSE_FLAG_EXCESS_VETO) != 0U);

    // Bad struct_size & non-zero reserved fail closed
    alignas(32) lmnk_space_board_step_params_t bad_step = step_p;
    bad_step.struct_size = 0U;
    LMNK_TEST_CHECK(lmnk_space_board_step(&board, &env, &bad_step, &pulse_out) ==
                    LMNK_ERR_INVALID_ARGUMENT);
    bad_step = step_p;
    bad_step.reserved2[0] = 1U;
    LMNK_TEST_CHECK(lmnk_space_board_step(&board, &env, &bad_step, &pulse_out) ==
                    LMNK_ERR_INVALID_ARGUMENT);

    // 4. Clean root slot 0 projects through external I/O aperture
    alignas(64) lmnk_boundary_pulse_t proj{};
    LMNK_TEST_CHECK(lmnk_space_board_project_external_io(&board, 0U, &proj) == LMNK_OK);
    LMNK_TEST_CHECK(proj.epoch_id == 1U);

    // 5. Local slot 3 observation taints root slot 0 -> both blocked & pulse_out zeroed
    lmnk_space_observation_params_t obs{};
    obs.struct_size = static_cast<uint32_t>(sizeof(obs));
    obs.flags = LMNK_SPACE_OBS_FLAG_OBSERVED;
    obs.epoch_id = 2U;
    obs.slot_idx = 3U;
    obs.pressure_q15 = 9000U;
    obs.chatter_q7 = 2U;
    LMNK_TEST_CHECK(lmnk_space_board_record_observation(&board, &obs) == LMNK_OK);

    lmnk_space_observation_params_t bad_obs = obs;
    bad_obs.reserved[0] = 1U;
    LMNK_TEST_CHECK(lmnk_space_board_record_observation(&board, &bad_obs) ==
                    LMNK_ERR_INVALID_ARGUMENT);

    LMNK_TEST_CHECK(lmnk_space_board_project_external_io(&board, 3U, &proj) ==
                    LMNK_ERR_EGRESS_BLOCKED);
    LMNK_TEST_CHECK(proj.epoch_id == 0U);
    proj.epoch_id = 777U;
    LMNK_TEST_CHECK(lmnk_space_board_project_external_io(&board, 0U, &proj) ==
                    LMNK_ERR_EGRESS_BLOCKED);
    LMNK_TEST_CHECK(proj.epoch_id == 0U);

    // 6. 33rd export: non-saturating 16-slot Q7/Q15 composition (`lmnk_compose_signed_slots_16x64`)
    alignas(64) lmnk_q7_t slot_profiles[16 * 64]{};
    for (size_t h = 0; h < 64; ++h) {
        slot_profiles[0 * 64 + h] = 48;
        slot_profiles[1 * 64 + h] = -16;
    }
    lmnk_compose_slots_params_t comp_p{};
    comp_p.struct_size = static_cast<uint32_t>(sizeof(comp_p));
    comp_p.flags = 0U;
    comp_p.source_space_mask = 0x0003U;
    comp_p.pull_space_mask = 0x0001U;
    comp_p.reject_space_mask = 0x0002U;
    comp_p.space_count = 2U;
    comp_p.global_scale_q7 = 128U;
    comp_p.weights_q7[0] = 128U;
    comp_p.weights_q7[1] = 64U;
    comp_p.slot_profiles = slot_profiles;
    alignas(64) lmnk_composed_phase_deltas_t comp_out{};
    LMNK_TEST_CHECK(lmnk_compose_signed_slots_16x64(&comp_p, &comp_out) == LMNK_OK);
    LMNK_TEST_CHECK(comp_out.q7[0] > 0);
    LMNK_TEST_CHECK(comp_out.q15[0] > 0);
    lmnk_compose_slots_params_t bad_comp = comp_p;
    bad_comp.struct_size = 0U;
    LMNK_TEST_CHECK(lmnk_compose_signed_slots_16x64(&bad_comp, &comp_out) ==
                    LMNK_ERR_INVALID_ARGUMENT);
}

} // namespace

int main() {
    test_static_invariants();
    test_handshake_config_and_inline_tagged_ptr();
    test_context_lifecycle_policy_decode_and_snapshot();
    test_kernels_and_generic_container();
    test_composite_space_board_five_exports();
    return 0;
}
