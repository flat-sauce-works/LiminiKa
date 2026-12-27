// name: ffi/tests/test_c_abi_smoke.cpp
// SPDX-License-Identifier: MIT OR Apache-2.0

/**
 * @file test_c_abi_smoke.cpp
 * @brief End-to-end C++20 ABI layout, parity, natural-alignment, Prefix-Compat, and adversarial
 *        verification for LiminiKa v0.11.0 (`0x00000B00`, 18 `extern "C"` exports, 36 PODs, 100%
 *        sizeof/alignof/offsetof coverage).
 */

#include <liminika/liminika.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

// ---------------------------------------------------------------------------
// Compile-time layout, alignment & offsetof parity assertions (all 36 PODs)
// ---------------------------------------------------------------------------
static_assert(LMNK_ABI_VERSION_HEX == 0x00000B00U);
static_assert(LMNK_ABI_COMPAT_MASK == 0xFFFF0000U);
static_assert(LMNK_ABI_IS_COMPATIBLE(0x00000B00U, 0x00000B00U));
static_assert(LMNK_ABI_IS_COMPATIBLE(0x00000B00U, 0x00000B05U));
static_assert(!LMNK_ABI_IS_COMPATIBLE(0x00000B00U, 0x00000A00U));
static_assert(!LMNK_ABI_IS_COMPATIBLE(0x00000B00U, 0x00000C00U));
static_assert(LMNK_ABI_IS_COMPATIBLE(0x00010302U, 0x00010000U));
static_assert(LMNK_ABI_IS_COMPATIBLE(0x00010302U, 0x000103FFU));
static_assert(!LMNK_ABI_IS_COMPATIBLE(0x00010302U, 0x00010400U));
static_assert(!LMNK_ABI_IS_COMPATIBLE(0x00010302U, 0x00020000U));
static_assert(LMNK_CONTAINER_FORMAT_VERSION_MAJOR == 0U);
static_assert(LMNK_CONTAINER_FORMAT_VERSION_MINOR == 2U);
static_assert(LMNK_CONTAINER_FORMAT_VERSION == 0x00000200U);
static_assert(LMNK_CONTAINER_FORMAT_VERSION < 0x00010000U);
static_assert(LMNK_ABI_VERSION_HEX < 0x00010000U);
static_assert(LMNK_CONTAINER_PROFILE_TRACE == 3U);
static_assert(LMNK_CONTAINER_PROFILE_BASE == 4U);
static_assert(LMNK_SECTION_PROVENANCE == 4U);
static_assert(LMNK_CPLUSPLUS >= 202002L);
static_assert(noexcept(lmnk_abi_version_hex()));
static_assert(lmnk_abi_info_init().struct_size == 64U);
static_assert(lmnk_kernel_policy_init().struct_size == 64U);
static_assert(lmnk_kernel_step_params_init().struct_size == 288U);
static_assert(lmnk_kernel_step_decision_init().struct_size == 32U);
static_assert(lmnk_public_eval_params_init().struct_size == 32U);
static_assert(lmnk_trace_bank_step_params_init().struct_size == 40U);
static_assert(lmnk_trace_bank_step_result_init().struct_size == 32U);
static_assert(lmnk_bound_bank_observe_params_init().struct_size == 104U);
static_assert(lmnk_container_write_params_init().struct_size == 32U);
static_assert(lmnk_container_verify_report_init().struct_size == 64U);
static_assert(lmnk_container_section_view_init().struct_size == 24U);
static_assert(lmnk_shadow_select_params_init().struct_size == 80U);
static_assert(lmnk_shadow_verdict_init().struct_size == 24U);

// 1. lmnk_policy_clause_t
static_assert(sizeof(lmnk_policy_clause_t) == 4U && alignof(lmnk_policy_clause_t) == 2U);
static_assert(offsetof(lmnk_policy_clause_t, watch_mask) == 0U);
static_assert(offsetof(lmnk_policy_clause_t, bad_pattern) == 2U);

// 2. lmnk_tag_clause_t
static_assert(sizeof(lmnk_tag_clause_t) == 2U && alignof(lmnk_tag_clause_t) == 1U);
static_assert(offsetof(lmnk_tag_clause_t, watch_mask) == 0U);
static_assert(offsetof(lmnk_tag_clause_t, bad_pattern) == 1U);

// 3. lmnk_scope_frame_t
static_assert(sizeof(lmnk_scope_frame_t) == 8U && alignof(lmnk_scope_frame_t) == 2U);
static_assert(offsetof(lmnk_scope_frame_t, focal_mask) == 0U);
static_assert(offsetof(lmnk_scope_frame_t, read_mask) == 2U);
static_assert(offsetof(lmnk_scope_frame_t, write_mask) == 4U);
static_assert(offsetof(lmnk_scope_frame_t, reserved) == 6U);

// 4. lmnk_port_observation_t
static_assert(sizeof(lmnk_port_observation_t) == 16U && alignof(lmnk_port_observation_t) == 4U);
static_assert(offsetof(lmnk_port_observation_t, locality_sig) == 0U);
static_assert(offsetof(lmnk_port_observation_t, pressure_q15) == 4U);
static_assert(offsetof(lmnk_port_observation_t, reserved) == 6U);
static_assert(offsetof(lmnk_port_observation_t, lacuna_code) == 8U);
static_assert(offsetof(lmnk_port_observation_t, policy_tag) == 9U);
static_assert(offsetof(lmnk_port_observation_t, restrict_mask) == 10U);
static_assert(offsetof(lmnk_port_observation_t, conflict_q7) == 11U);
static_assert(offsetof(lmnk_port_observation_t, deficit_q7) == 12U);
static_assert(offsetof(lmnk_port_observation_t, confidence_q7) == 13U);
static_assert(offsetof(lmnk_port_observation_t, obs_flags) == 14U);
static_assert(offsetof(lmnk_port_observation_t, age_epochs) == 15U);

// 5. lmnk_boundary_pulse_t (natural align(4) <= 8 B, 64 B)
static_assert(sizeof(lmnk_boundary_pulse_t) == 64U && alignof(lmnk_boundary_pulse_t) == 4U);
static_assert(offsetof(lmnk_boundary_pulse_t, epoch_id) == 0U);
static_assert(offsetof(lmnk_boundary_pulse_t, locality_sig) == 4U);
static_assert(offsetof(lmnk_boundary_pulse_t, parent_delta_epochs) == 8U);
static_assert(offsetof(lmnk_boundary_pulse_t, source_port_mask) == 12U);
static_assert(offsetof(lmnk_boundary_pulse_t, selected_port_mask) == 14U);
static_assert(offsetof(lmnk_boundary_pulse_t, dropped_port_mask) == 16U);
static_assert(offsetof(lmnk_boundary_pulse_t, vetoed_clause_mask) == 18U);
static_assert(offsetof(lmnk_boundary_pulse_t, egress_blocked_mask) == 20U);
static_assert(offsetof(lmnk_boundary_pulse_t, pressure_q15) == 22U);
static_assert(offsetof(lmnk_boundary_pulse_t, pressure_delta_q15) == 24U);
static_assert(offsetof(lmnk_boundary_pulse_t, pulse_flags) == 26U);
static_assert(offsetof(lmnk_boundary_pulse_t, tension_port_mask) == 28U);
static_assert(offsetof(lmnk_boundary_pulse_t, space_tag) == 30U);
static_assert(offsetof(lmnk_boundary_pulse_t, active_lane_mask) == 32U);
static_assert(offsetof(lmnk_boundary_pulse_t, primary_lane) == 33U);
static_assert(offsetof(lmnk_boundary_pulse_t, tag_violation_mask) == 34U);
static_assert(offsetof(lmnk_boundary_pulse_t, active_tag_mask) == 35U);
static_assert(offsetof(lmnk_boundary_pulse_t, taint_restrict_mask) == 36U);
static_assert(offsetof(lmnk_boundary_pulse_t, state_code) == 37U);
static_assert(offsetof(lmnk_boundary_pulse_t, trigger_code) == 38U);
static_assert(offsetof(lmnk_boundary_pulse_t, headroom_q7) == 39U);
static_assert(offsetof(lmnk_boundary_pulse_t, deficit_q7) == 40U);
static_assert(offsetof(lmnk_boundary_pulse_t, conflict_q7) == 41U);
static_assert(offsetof(lmnk_boundary_pulse_t, residual_q7) == 42U);
static_assert(offsetof(lmnk_boundary_pulse_t, verified_link_count) == 43U);
static_assert(offsetof(lmnk_boundary_pulse_t, budget_remaining) == 44U);
static_assert(offsetof(lmnk_boundary_pulse_t, confidence_q7) == 45U);
static_assert(offsetof(lmnk_boundary_pulse_t, tension_q7) == 46U);
static_assert(offsetof(lmnk_boundary_pulse_t, tension_kind) == 47U);
static_assert(offsetof(lmnk_boundary_pulse_t, reserved) == 48U);

// 6. lmnk_lacuna_rule_table_t (natural align(1), 64 B)
static_assert(sizeof(lmnk_lacuna_rule_table_t) == 64U && alignof(lmnk_lacuna_rule_table_t) == 1U);
static_assert(offsetof(lmnk_lacuna_rule_table_t, packed) == 0U);

// 7. lmnk_reject_filter_t (natural align(1), 64 B)
static_assert(sizeof(lmnk_reject_filter_t) == 64U && alignof(lmnk_reject_filter_t) == 1U);
static_assert(offsetof(lmnk_reject_filter_t, packed) == 0U);

// 8. lmnk_port_spec_t
static_assert(sizeof(lmnk_port_spec_t) == 4U && alignof(lmnk_port_spec_t) == 1U);
static_assert(offsetof(lmnk_port_spec_t, policy_tag) == 0U);
static_assert(offsetof(lmnk_port_spec_t, restrict_mask) == 1U);
static_assert(offsetof(lmnk_port_spec_t, role_flags) == 2U);
static_assert(offsetof(lmnk_port_spec_t, reserved) == 3U);

// 9. lmnk_lane_spec_t
static_assert(sizeof(lmnk_lane_spec_t) == 8U && alignof(lmnk_lane_spec_t) == 2U);
static_assert(offsetof(lmnk_lane_spec_t, port_mask) == 0U);
static_assert(offsetof(lmnk_lane_spec_t, required_mask) == 2U);
static_assert(offsetof(lmnk_lane_spec_t, base_priority_q7) == 4U);
static_assert(offsetof(lmnk_lane_spec_t, lane_flags) == 5U);
static_assert(offsetof(lmnk_lane_spec_t, reserved) == 6U);

// 10. lmnk_space_topology_t
static_assert(sizeof(lmnk_space_topology_t) == 216U && alignof(lmnk_space_topology_t) == 2U);
static_assert(offsetof(lmnk_space_topology_t, valid_port_mask) == 0U);
static_assert(offsetof(lmnk_space_topology_t, pinned_port_mask) == 2U);
static_assert(offsetof(lmnk_space_topology_t, port_count) == 4U);
static_assert(offsetof(lmnk_space_topology_t, lane_count) == 5U);
static_assert(offsetof(lmnk_space_topology_t, flags) == 6U);
static_assert(offsetof(lmnk_space_topology_t, reserved) == 7U);
static_assert(offsetof(lmnk_space_topology_t, ports) == 8U);
static_assert(offsetof(lmnk_space_topology_t, lanes) == 72U);
static_assert(offsetof(lmnk_space_topology_t, policy_clauses) == 136U);
static_assert(offsetof(lmnk_space_topology_t, tag_clauses) == 200U);

// 11. lmnk_physical_bound_spec_t
static_assert(sizeof(lmnk_physical_bound_spec_t) == 8U &&
              alignof(lmnk_physical_bound_spec_t) == 2U);
static_assert(offsetof(lmnk_physical_bound_spec_t, ceiling_q15) == 0U);
static_assert(offsetof(lmnk_physical_bound_spec_t, floor_q15) == 2U);
static_assert(offsetof(lmnk_physical_bound_spec_t, ema_shift) == 4U);
static_assert(offsetof(lmnk_physical_bound_spec_t, recovery_q7) == 5U);
static_assert(offsetof(lmnk_physical_bound_spec_t, min_headroom_q7) == 6U);
static_assert(offsetof(lmnk_physical_bound_spec_t, reserved) == 7U);

// 12. lmnk_resource_bound_t
static_assert(sizeof(lmnk_resource_bound_t) == 8U && alignof(lmnk_resource_bound_t) == 2U);
static_assert(offsetof(lmnk_resource_bound_t, baseline_q15) == 0U);
static_assert(offsetof(lmnk_resource_bound_t, headroom_q7) == 2U);
static_assert(offsetof(lmnk_resource_bound_t, deficit_q7) == 3U);
static_assert(offsetof(lmnk_resource_bound_t, status_flags) == 4U);
static_assert(offsetof(lmnk_resource_bound_t, reserved) == 5U);

// 13. lmnk_energy_trace_t
static_assert(sizeof(lmnk_energy_trace_t) == 4U && alignof(lmnk_energy_trace_t) == 1U);
static_assert(offsetof(lmnk_energy_trace_t, level_q7) == 0U);
static_assert(offsetof(lmnk_energy_trace_t, floor_q7) == 1U);
static_assert(offsetof(lmnk_energy_trace_t, deposit_count) == 2U);
static_assert(offsetof(lmnk_energy_trace_t, emit_count) == 3U);

// 14. lmnk_kernel_state_t
static_assert(sizeof(lmnk_kernel_state_t) == 20U && alignof(lmnk_kernel_state_t) == 4U);
static_assert(offsetof(lmnk_kernel_state_t, epoch_id) == 0U);
static_assert(offsetof(lmnk_kernel_state_t, resource_bound) == 4U);
static_assert(offsetof(lmnk_kernel_state_t, residual_trace) == 12U);
static_assert(offsetof(lmnk_kernel_state_t, reserved) == 16U);

// 15. lmnk_residual_policy_t
static_assert(sizeof(lmnk_residual_policy_t) == 4U && alignof(lmnk_residual_policy_t) == 1U);
static_assert(offsetof(lmnk_residual_policy_t, mode) == 0U);
static_assert(offsetof(lmnk_residual_policy_t, decay_shift) == 1U);
static_assert(offsetof(lmnk_residual_policy_t, emit_cost_q7) == 2U);
static_assert(offsetof(lmnk_residual_policy_t, floor_q7) == 3U);

// 16. lmnk_contact_lens_t
static_assert(sizeof(lmnk_contact_lens_t) == 16U && alignof(lmnk_contact_lens_t) == 4U);
static_assert(offsetof(lmnk_contact_lens_t, reference_sig) == 0U);
static_assert(offsetof(lmnk_contact_lens_t, sig_band_mask) == 4U);
static_assert(offsetof(lmnk_contact_lens_t, channel_mask) == 8U);
static_assert(offsetof(lmnk_contact_lens_t, accept_roles) == 10U);
static_assert(offsetof(lmnk_contact_lens_t, forbid_roles) == 11U);
static_assert(offsetof(lmnk_contact_lens_t, accept_tags) == 12U);
static_assert(offsetof(lmnk_contact_lens_t, forbid_tags) == 13U);
static_assert(offsetof(lmnk_contact_lens_t, lens_flags) == 14U);
static_assert(offsetof(lmnk_contact_lens_t, reserved) == 15U);

// 17. lmnk_junction_policy_t
static_assert(sizeof(lmnk_junction_policy_t) == 16U && alignof(lmnk_junction_policy_t) == 1U);
static_assert(offsetof(lmnk_junction_policy_t, tag_clauses) == 0U);

// 18. lmnk_trace_slot_t
static_assert(sizeof(lmnk_trace_slot_t) == 16U && alignof(lmnk_trace_slot_t) == 4U);
static_assert(offsetof(lmnk_trace_slot_t, id) == 0U);
static_assert(offsetof(lmnk_trace_slot_t, locality_sig) == 4U);
static_assert(offsetof(lmnk_trace_slot_t, trace) == 8U);
static_assert(offsetof(lmnk_trace_slot_t, policy_tag) == 12U);
static_assert(offsetof(lmnk_trace_slot_t, restrict_mask) == 13U);
static_assert(offsetof(lmnk_trace_slot_t, age_epochs) == 14U);
static_assert(offsetof(lmnk_trace_slot_t, flags) == 15U);

// 19. lmnk_bound_summary_t
static_assert(sizeof(lmnk_bound_summary_t) == 8U && alignof(lmnk_bound_summary_t) == 1U);
static_assert(offsetof(lmnk_bound_summary_t, min_headroom_q7) == 0U);
static_assert(offsetof(lmnk_bound_summary_t, max_deficit_q7) == 1U);
static_assert(offsetof(lmnk_bound_summary_t, bottleneck_axis) == 2U);
static_assert(offsetof(lmnk_bound_summary_t, any_ceiling_or_fault) == 3U);
static_assert(offsetof(lmnk_bound_summary_t, permit_irreversible) == 4U);
static_assert(offsetof(lmnk_bound_summary_t, reserved) == 5U);

// 20. lmnk_abi_info_t
static_assert(sizeof(lmnk_abi_info_t) == 64U && alignof(lmnk_abi_info_t) == alignof(uint64_t));
static_assert(offsetof(lmnk_abi_info_t, struct_size) == 0U);
static_assert(offsetof(lmnk_abi_info_t, abi_version_hex) == 4U);
static_assert(offsetof(lmnk_abi_info_t, capability_flags) == 8U);
static_assert(offsetof(lmnk_abi_info_t, container_signature) == 16U);
static_assert(offsetof(lmnk_abi_info_t, container_version_hex) == 20U);
static_assert(offsetof(lmnk_abi_info_t, size_port_observation) == 24U);
static_assert(offsetof(lmnk_abi_info_t, size_boundary_pulse) == 28U);
static_assert(offsetof(lmnk_abi_info_t, size_space_topology) == 32U);
static_assert(offsetof(lmnk_abi_info_t, size_kernel_state) == 36U);
static_assert(offsetof(lmnk_abi_info_t, size_trace_bank) == 40U);
static_assert(offsetof(lmnk_abi_info_t, size_bound_bank) == 44U);
static_assert(offsetof(lmnk_abi_info_t, size_rule_table) == 48U);
static_assert(offsetof(lmnk_abi_info_t, size_bound_summary) == 52U);
static_assert(offsetof(lmnk_abi_info_t, reserved_tail) == 56U);

// 21. lmnk_kernel_policy_t
static_assert(sizeof(lmnk_kernel_policy_t) == 64U &&
              alignof(lmnk_kernel_policy_t) == alignof(uint64_t));
static_assert(offsetof(lmnk_kernel_policy_t, struct_size) == 0U);
static_assert(offsetof(lmnk_kernel_policy_t, bound_spec) == 4U);
static_assert(offsetof(lmnk_kernel_policy_t, residual) == 12U);
static_assert(offsetof(lmnk_kernel_policy_t, contact_lens) == 16U);
static_assert(offsetof(lmnk_kernel_policy_t, junction_policy) == 32U);
static_assert(offsetof(lmnk_kernel_policy_t, step_budget_limit) == 48U);
static_assert(offsetof(lmnk_kernel_policy_t, reserved) == 49U);
static_assert(offsetof(lmnk_kernel_policy_t, reserved_tail) == 56U);

// 22. lmnk_kernel_step_params_t
static_assert(sizeof(lmnk_kernel_step_params_t) == 288U &&
              alignof(lmnk_kernel_step_params_t) == alignof(uint64_t));
static_assert(offsetof(lmnk_kernel_step_params_t, struct_size) == 0U);
static_assert(offsetof(lmnk_kernel_step_params_t, scope) == 4U);
static_assert(offsetof(lmnk_kernel_step_params_t, observations) == 12U);
static_assert(offsetof(lmnk_kernel_step_params_t, load_sample_q15) == 268U);
static_assert(offsetof(lmnk_kernel_step_params_t, external_fault) == 270U);
static_assert(offsetof(lmnk_kernel_step_params_t, reserved) == 271U);
static_assert(offsetof(lmnk_kernel_step_params_t, lane_scores_q7) == 272U);
static_assert(offsetof(lmnk_kernel_step_params_t, reserved_tail) == 280U);

// 23. lmnk_kernel_step_decision_t
static_assert(sizeof(lmnk_kernel_step_decision_t) == 32U &&
              alignof(lmnk_kernel_step_decision_t) == alignof(uint64_t));
static_assert(offsetof(lmnk_kernel_step_decision_t, struct_size) == 0U);
static_assert(offsetof(lmnk_kernel_step_decision_t, resolved_port_mask) == 4U);
static_assert(offsetof(lmnk_kernel_step_decision_t, dropped_port_mask) == 6U);
static_assert(offsetof(lmnk_kernel_step_decision_t, egress_blocked_mask) == 8U);
static_assert(offsetof(lmnk_kernel_step_decision_t, candidate_mask) == 10U);
static_assert(offsetof(lmnk_kernel_step_decision_t, primary_lane) == 12U);
static_assert(offsetof(lmnk_kernel_step_decision_t, active_lane_mask) == 13U);
static_assert(offsetof(lmnk_kernel_step_decision_t, decision_flags) == 14U);
static_assert(offsetof(lmnk_kernel_step_decision_t, emitted_residual_q7) == 15U);
static_assert(offsetof(lmnk_kernel_step_decision_t, budget_remaining) == 16U);
static_assert(offsetof(lmnk_kernel_step_decision_t, junction_link_count) == 17U);
static_assert(offsetof(lmnk_kernel_step_decision_t, junction_vetoed_pairs) == 18U);
static_assert(offsetof(lmnk_kernel_step_decision_t, action_clearance_count) == 19U);
static_assert(offsetof(lmnk_kernel_step_decision_t, commit_clearance_count) == 20U);
static_assert(offsetof(lmnk_kernel_step_decision_t, reserved) == 21U);
static_assert(offsetof(lmnk_kernel_step_decision_t, reserved_tail) == 24U);

// 24. lmnk_public_eval_params_t
static_assert(sizeof(lmnk_public_eval_params_t) == 32U &&
              alignof(lmnk_public_eval_params_t) == alignof(uint64_t));
static_assert(offsetof(lmnk_public_eval_params_t, struct_size) == 0U);
static_assert(offsetof(lmnk_public_eval_params_t, locality_sig) == 4U);
static_assert(offsetof(lmnk_public_eval_params_t, pressure_q15) == 8U);
static_assert(offsetof(lmnk_public_eval_params_t, load_sample_q15) == 10U);
static_assert(offsetof(lmnk_public_eval_params_t, raw_lanes4) == 12U);
static_assert(offsetof(lmnk_public_eval_params_t, policy_tag) == 13U);
static_assert(offsetof(lmnk_public_eval_params_t, restrict_mask) == 14U);
static_assert(offsetof(lmnk_public_eval_params_t, conflict_q7) == 15U);
static_assert(offsetof(lmnk_public_eval_params_t, deficit_q7) == 16U);
static_assert(offsetof(lmnk_public_eval_params_t, confidence_q7) == 17U);
static_assert(offsetof(lmnk_public_eval_params_t, external_fault) == 18U);
static_assert(offsetof(lmnk_public_eval_params_t, active_mask) == 19U);
static_assert(offsetof(lmnk_public_eval_params_t, reserved) == 20U);
static_assert(offsetof(lmnk_public_eval_params_t, reserved_tail) == 24U);

// 25. lmnk_trace_bank_t
static_assert(sizeof(lmnk_trace_bank_t) == 256U && alignof(lmnk_trace_bank_t) == 4U);
static_assert(offsetof(lmnk_trace_bank_t, slots) == 0U);

// 26. lmnk_trace_bank_step_params_t
static_assert(sizeof(lmnk_trace_bank_step_params_t) == 40U &&
              alignof(lmnk_trace_bank_step_params_t) == alignof(uint64_t));
static_assert(offsetof(lmnk_trace_bank_step_params_t, struct_size) == 0U);
static_assert(offsetof(lmnk_trace_bank_step_params_t, op) == 4U);
static_assert(offsetof(lmnk_trace_bank_step_params_t, id) == 8U);
static_assert(offsetof(lmnk_trace_bank_step_params_t, locality_sig) == 12U);
static_assert(offsetof(lmnk_trace_bank_step_params_t, sig_band_mask) == 16U);
static_assert(offsetof(lmnk_trace_bank_step_params_t, policy_tag) == 20U);
static_assert(offsetof(lmnk_trace_bank_step_params_t, restrict_mask) == 21U);
static_assert(offsetof(lmnk_trace_bank_step_params_t, amount_q7) == 22U);
static_assert(offsetof(lmnk_trace_bank_step_params_t, floor_q7) == 23U);
static_assert(offsetof(lmnk_trace_bank_step_params_t, threshold_q7) == 24U);
static_assert(offsetof(lmnk_trace_bank_step_params_t, emit_cost_q7) == 25U);
static_assert(offsetof(lmnk_trace_bank_step_params_t, decay_shift) == 26U);
static_assert(offsetof(lmnk_trace_bank_step_params_t, forbid_tags) == 27U);
static_assert(offsetof(lmnk_trace_bank_step_params_t, forbid_restrict) == 28U);
static_assert(offsetof(lmnk_trace_bank_step_params_t, reserved) == 29U);
static_assert(offsetof(lmnk_trace_bank_step_params_t, reserved_tail) == 32U);

// 27. lmnk_trace_bank_step_result_t
static_assert(sizeof(lmnk_trace_bank_step_result_t) == 32U &&
              alignof(lmnk_trace_bank_step_result_t) == alignof(uint64_t));
static_assert(offsetof(lmnk_trace_bank_step_result_t, struct_size) == 0U);
static_assert(offsetof(lmnk_trace_bank_step_result_t, id) == 4U);
static_assert(offsetof(lmnk_trace_bank_step_result_t, slot_index) == 8U);
static_assert(offsetof(lmnk_trace_bank_step_result_t, active_count) == 10U);
static_assert(offsetof(lmnk_trace_bank_step_result_t, pinned_count) == 12U);
static_assert(offsetof(lmnk_trace_bank_step_result_t, reclaimed_count) == 14U);
static_assert(offsetof(lmnk_trace_bank_step_result_t, found) == 16U);
static_assert(offsetof(lmnk_trace_bank_step_result_t, emitted_q7) == 17U);
static_assert(offsetof(lmnk_trace_bank_step_result_t, matched_bands) == 18U);
static_assert(offsetof(lmnk_trace_bank_step_result_t, policy_tag) == 19U);
static_assert(offsetof(lmnk_trace_bank_step_result_t, restrict_mask) == 20U);
static_assert(offsetof(lmnk_trace_bank_step_result_t, reserved) == 21U);
static_assert(offsetof(lmnk_trace_bank_step_result_t, reserved_tail) == 24U);

// 28. lmnk_bound_bank_t (natural align(2), 132 B)
static_assert(sizeof(lmnk_bound_bank_t) == 132U && alignof(lmnk_bound_bank_t) == 2U);
static_assert(offsetof(lmnk_bound_bank_t, axis_count) == 0U);
static_assert(offsetof(lmnk_bound_bank_t, reserved) == 1U);
static_assert(offsetof(lmnk_bound_bank_t, specs) == 4U);
static_assert(offsetof(lmnk_bound_bank_t, bounds) == 68U);

// 29. lmnk_bound_bank_observe_params_t
static_assert(sizeof(lmnk_bound_bank_observe_params_t) == 104U &&
              alignof(lmnk_bound_bank_observe_params_t) == alignof(uint64_t));
static_assert(offsetof(lmnk_bound_bank_observe_params_t, struct_size) == 0U);
static_assert(offsetof(lmnk_bound_bank_observe_params_t, op) == 4U);
static_assert(offsetof(lmnk_bound_bank_observe_params_t, axis_count) == 8U);
static_assert(offsetof(lmnk_bound_bank_observe_params_t, reserved) == 9U);
static_assert(offsetof(lmnk_bound_bank_observe_params_t, specs) == 12U);
static_assert(offsetof(lmnk_bound_bank_observe_params_t, samples_q15) == 76U);
static_assert(offsetof(lmnk_bound_bank_observe_params_t, fault_mask) == 92U);
static_assert(offsetof(lmnk_bound_bank_observe_params_t, reserved_pad) == 93U);
static_assert(offsetof(lmnk_bound_bank_observe_params_t, reserved_tail) == 96U);

// 30. lmnk_section_input_t
static_assert(sizeof(lmnk_section_input_t) == sizeof(const uint8_t*) + sizeof(size_t) + 8U);
static_assert(alignof(lmnk_section_input_t) == alignof(const uint8_t*));
static_assert(offsetof(lmnk_section_input_t, payload) == 0U);
static_assert(offsetof(lmnk_section_input_t, payload_len) == sizeof(const uint8_t*));
static_assert(offsetof(lmnk_section_input_t, kind) == sizeof(const uint8_t*) + sizeof(size_t));
static_assert(offsetof(lmnk_section_input_t, flags) ==
              sizeof(const uint8_t*) + sizeof(size_t) + 2U);
static_assert(offsetof(lmnk_section_input_t, reserved) ==
              sizeof(const uint8_t*) + sizeof(size_t) + 4U);

// 31. lmnk_container_write_params_t
static_assert(sizeof(lmnk_container_write_params_t) == 32U &&
              alignof(lmnk_container_write_params_t) == alignof(uint64_t));
static_assert(offsetof(lmnk_container_write_params_t, struct_size) == 0U);
static_assert(offsetof(lmnk_container_write_params_t, container_flags) == 4U);
static_assert(offsetof(lmnk_container_write_params_t, topology_crc32) == 8U);
static_assert(offsetof(lmnk_container_write_params_t, profile_kind) == 12U);
static_assert(offsetof(lmnk_container_write_params_t, format_minor) == 14U);
static_assert(offsetof(lmnk_container_write_params_t, domain_tag) == 16U);
static_assert(offsetof(lmnk_container_write_params_t, reserved_tail) == 24U);

// 32. lmnk_container_verify_report_t
static_assert(sizeof(lmnk_container_verify_report_t) == 64U &&
              alignof(lmnk_container_verify_report_t) == alignof(uint64_t));
static_assert(offsetof(lmnk_container_verify_report_t, struct_size) == 0U);
static_assert(offsetof(lmnk_container_verify_report_t, signature) == 4U);
static_assert(offsetof(lmnk_container_verify_report_t, version) == 8U);
static_assert(offsetof(lmnk_container_verify_report_t, topology_crc32) == 12U);
static_assert(offsetof(lmnk_container_verify_report_t, container_flags) == 16U);
static_assert(offsetof(lmnk_container_verify_report_t, profile_kind) == 20U);
static_assert(offsetof(lmnk_container_verify_report_t, format_minor) == 22U);
static_assert(offsetof(lmnk_container_verify_report_t, total_size) == 24U);
static_assert(offsetof(lmnk_container_verify_report_t, domain_tag) == 32U);
static_assert(offsetof(lmnk_container_verify_report_t, header_crc32) == 40U);
static_assert(offsetof(lmnk_container_verify_report_t, section_table_crc32) == 44U);
static_assert(offsetof(lmnk_container_verify_report_t, section_count) == 48U);
static_assert(offsetof(lmnk_container_verify_report_t, is_local) == 50U);
static_assert(offsetof(lmnk_container_verify_report_t, is_portable) == 51U);
static_assert(offsetof(lmnk_container_verify_report_t, reserved) == 52U);
static_assert(offsetof(lmnk_container_verify_report_t, reserved_tail) == 56U);

// 33. lmnk_container_section_view_t (pointer-free fixed 24 B across 32-bit and 64-bit)
static_assert(sizeof(lmnk_container_section_view_t) == 24U &&
              alignof(lmnk_container_section_view_t) == alignof(uint64_t));
static_assert(offsetof(lmnk_container_section_view_t, struct_size) == 0U);
static_assert(offsetof(lmnk_container_section_view_t, kind) == 4U);
static_assert(offsetof(lmnk_container_section_view_t, flags) == 6U);
static_assert(offsetof(lmnk_container_section_view_t, offset) == 8U);
static_assert(offsetof(lmnk_container_section_view_t, payload_len) == 12U);
static_assert(offsetof(lmnk_container_section_view_t, reserved_tail) == 16U);

// 34. lmnk_shadow_branch_t (natural align(4), 16 B)
static_assert(sizeof(lmnk_shadow_branch_t) == 16U && alignof(lmnk_shadow_branch_t) == 4U);
static_assert(offsetof(lmnk_shadow_branch_t, lacuna) == 0U);
static_assert(offsetof(lmnk_shadow_branch_t, flags) == 1U);
static_assert(offsetof(lmnk_shadow_branch_t, reserved) == 2U);
static_assert(offsetof(lmnk_shadow_branch_t, cost) == 4U);
static_assert(offsetof(lmnk_shadow_branch_t, branch_tag) == 8U);
static_assert(offsetof(lmnk_shadow_branch_t, reserved_tail) == 12U);

// 35. lmnk_shadow_select_params_t (natural alignof(uint64_t), 80 B)
static_assert(sizeof(lmnk_shadow_select_params_t) == 80U &&
              alignof(lmnk_shadow_select_params_t) == alignof(uint64_t));
static_assert(offsetof(lmnk_shadow_select_params_t, struct_size) == 0U);
static_assert(offsetof(lmnk_shadow_select_params_t, zone_mode) == 4U);
static_assert(offsetof(lmnk_shadow_select_params_t, active_mask) == 5U);
static_assert(offsetof(lmnk_shadow_select_params_t, required_mask) == 6U);
static_assert(offsetof(lmnk_shadow_select_params_t, flags) == 7U);
static_assert(offsetof(lmnk_shadow_select_params_t, branches) == 8U);
static_assert(offsetof(lmnk_shadow_select_params_t, reserved_tail) == 72U);

// 36. lmnk_shadow_verdict_t (natural alignof(uint64_t), 24 B)
static_assert(sizeof(lmnk_shadow_verdict_t) == 24U &&
              alignof(lmnk_shadow_verdict_t) == alignof(uint64_t));
static_assert(offsetof(lmnk_shadow_verdict_t, struct_size) == 0U);
static_assert(offsetof(lmnk_shadow_verdict_t, status) == 4U);
static_assert(offsetof(lmnk_shadow_verdict_t, outcome_lacuna) == 5U);
static_assert(offsetof(lmnk_shadow_verdict_t, selected_slot) == 6U);
static_assert(offsetof(lmnk_shadow_verdict_t, why_rejected_mask) == 7U);
static_assert(offsetof(lmnk_shadow_verdict_t, selected_cost) == 8U);
static_assert(offsetof(lmnk_shadow_verdict_t, selected_branch_tag) == 12U);
static_assert(offsetof(lmnk_shadow_verdict_t, reserved_tail) == 16U);

namespace {

void require(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL at %s:%d: %s\n", __FILE__, line, expr);
        std::exit(1);
    }
}

#define LMNK_CHECK(expr) require((expr), #expr, __LINE__)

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

void test_handshake_and_prefix_compat() {
    LMNK_CHECK(lmnk_abi_version_hex() == LMNK_ABI_VERSION_HEX);
    LMNK_CHECK(std::strcmp(lmnk_abi_version_string(), LMNK_ABI_VERSION_STRING) == 0);
    LMNK_CHECK(std::strcmp(lmnk_status_to_string(LMNK_OK), "LMNK_OK") == 0);
    LMNK_CHECK(std::strcmp(lmnk_status_to_string(LMNK_ERR_STRUCT_SIZE), "LMNK_ERR_STRUCT_SIZE") ==
               0);
    LMNK_CHECK(std::strcmp(lmnk_status_to_string(LMNK_ERR_POINTER_OVERLAP),
                           "LMNK_ERR_POINTER_OVERLAP") == 0);
    LMNK_CHECK(std::strcmp(lmnk_status_to_string(LMNK_ERR_POLICY_INVALID),
                           "LMNK_ERR_POLICY_INVALID") == 0);

    // Asymmetric v1.x SemVer check matching Rust `is_abi_version_compatible_against(rt, caller)`.
    LMNK_CHECK(LMNK_ABI_IS_COMPATIBLE(0x00010100U, 0x00010000U) != 0);
    LMNK_CHECK(LMNK_ABI_IS_COMPATIBLE(0x00010000U, 0x00010100U) == 0);
    LMNK_CHECK(LMNK_ABI_IS_COMPATIBLE(0x00020000U, 0x00010000U) == 0);
    LMNK_CHECK(LMNK_ABI_IS_COMPATIBLE(0x00010000U, 0x00020000U) == 0);

    lmnk_abi_info_t info = lmnk_abi_info_init();
    LMNK_CHECK(lmnk_abi_info(&info) == LMNK_OK);
    LMNK_CHECK(info.abi_version_hex == LMNK_ABI_VERSION_HEX);
    LMNK_CHECK((info.capability_flags & LMNK_CAP_ZERO_ALLOC_CORE) != 0ULL);
    LMNK_CHECK((info.capability_flags & LMNK_CAP_ZERO_FLOAT_KERNEL) != 0ULL);
    LMNK_CHECK((info.capability_flags & LMNK_CAP_CONTAINER_CRC32) != 0ULL);
    LMNK_CHECK((info.capability_flags & LMNK_CAP_LACUNA_TABLE_64B) != 0ULL);
    LMNK_CHECK((info.capability_flags & LMNK_CAP_SHADOW_SELECT) != 0ULL);
    LMNK_CHECK(info.container_signature == LMNK_CONTAINER_SIGNATURE);
    LMNK_CHECK(info.container_version_hex == LMNK_CONTAINER_FORMAT_VERSION);
    LMNK_CHECK(info.size_port_observation == sizeof(lmnk_port_observation_t));
    LMNK_CHECK(info.size_boundary_pulse == sizeof(lmnk_boundary_pulse_t));
    LMNK_CHECK(info.size_space_topology == sizeof(lmnk_space_topology_t));
    LMNK_CHECK(info.size_kernel_state == sizeof(lmnk_kernel_state_t));
    LMNK_CHECK(info.size_trace_bank == sizeof(lmnk_trace_bank_t));
    LMNK_CHECK(info.size_bound_bank == sizeof(lmnk_bound_bank_t));
    LMNK_CHECK(info.size_rule_table == sizeof(lmnk_lacuna_rule_table_t));
    LMNK_CHECK(info.size_bound_summary == sizeof(lmnk_bound_summary_t));
    LMNK_CHECK(info.reserved_tail == 0ULL);

    // Case B Prefix-Compat output: caller allocates larger 72 B buffer; DLL stamps 64 and zeros
    // trailing 8 bytes.
    struct ExtendedAbiInfo {
        lmnk_abi_info_t base;
        uint8_t tail[8];
    };
    ExtendedAbiInfo ext{};
    std::memset(ext.tail, 0xCC, sizeof(ext.tail));
    ext.base.struct_size = static_cast<uint32_t>(sizeof(ext));
    LMNK_CHECK(lmnk_abi_info(&ext.base) == LMNK_OK);
    LMNK_CHECK(ext.base.struct_size == sizeof(lmnk_abi_info_t));
    for (uint8_t b : ext.tail) {
        LMNK_CHECK(b == 0U);
    }

    // Fail-closed NULL and out-of-range struct_size checks.
    LMNK_CHECK(lmnk_abi_info(nullptr) == LMNK_ERR_NULL_POINTER);
    info.struct_size = 4U;
    LMNK_CHECK(lmnk_abi_info(&info) == LMNK_ERR_STRUCT_SIZE);
    info.struct_size = static_cast<uint32_t>(sizeof(info) + 257U);
    LMNK_CHECK(lmnk_abi_info(&info) == LMNK_ERR_STRUCT_SIZE);
}

void test_spatial_kernel_and_natural_alignment() {
    lmnk_space_topology_t topo{};
    topo.flags = LMNK_TOPOLOGY_FLAG_ALLOW_BYPASS;
    topo.port_count = 3U;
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

    // Finalize derives masks deterministically, is idempotent, and rejects dirty tails atomically.
    LMNK_CHECK(lmnk_topology_finalize(nullptr) == LMNK_ERR_NULL_POINTER);
    LMNK_CHECK(lmnk_topology_finalize(&topo) == LMNK_OK);
    LMNK_CHECK(topo.valid_port_mask == 0x0007U && topo.pinned_port_mask == 0x0001U);
    const lmnk_space_topology_t after_first_finalize = topo;
    LMNK_CHECK(lmnk_topology_finalize(&topo) == LMNK_OK);
    LMNK_CHECK(std::memcmp(&topo, &after_first_finalize, sizeof(topo)) == 0);
    LMNK_CHECK(lmnk_topology_validate(&topo) == LMNK_OK);

    lmnk_space_topology_t dirty_tail = topo;
    dirty_tail.valid_port_mask = 0xFFFFU;
    dirty_tail.ports[3].policy_tag = 1U;
    const lmnk_space_topology_t dirty_before = dirty_tail;
    LMNK_CHECK(lmnk_topology_finalize(&dirty_tail) == LMNK_ERR_TOPOLOGY_INVALID);
    LMNK_CHECK(std::memcmp(&dirty_tail, &dirty_before, sizeof(dirty_before)) == 0);

    lmnk_space_topology_t bad_topo = topo;
    bad_topo.lanes[0].port_mask = 0x0010U;
    LMNK_CHECK(lmnk_topology_validate(&bad_topo) == LMNK_ERR_TOPOLOGY_INVALID);

    lmnk_kernel_state_t state{};
    LMNK_CHECK(lmnk_kernel_state_init(8192U, 0U, &state) == LMNK_OK);
    LMNK_CHECK(lmnk_kernel_state_init(40000U, 0U, &state) == LMNK_ERR_INVALID_ARGUMENT);

    lmnk_kernel_policy_t policy = lmnk_kernel_policy_init();
    policy.bound_spec = {24576U, 2048U, 3U, 8U, 32U, 0U};
    policy.residual = {static_cast<uint8_t>(LMNK_KERNEL_MODE_STRICT), 2U, 16U, 0U};
    policy.contact_lens.channel_mask = static_cast<uint16_t>(LMNK_FULL_CHANNEL_MASK);
    policy.junction_policy.tag_clauses[0] = topo.tag_clauses[0];
    policy.step_budget_limit = 4U;

    // 1. Nominal interior step writing into an intentionally NON-64B-aligned (8 B offset) buffer
    //    proving standard allocator / ctypes / P/Invoke compatibility without align(64).
    alignas(64) struct Non64AlignedPulseHolder {
        uint64_t prefix_8b;
        lmnk_boundary_pulse_t pulse;
    } holder{};
    LMNK_CHECK((reinterpret_cast<std::uintptr_t>(&holder.pulse) % 64U) == 8U);

    lmnk_kernel_step_params_t params = lmnk_kernel_step_params_init();
    params.scope = {0x0001U, 0x0001U, 0x0002U, 0U};
    params.load_sample_q15 = 8192U;
    params.observations[0].lacuna_code = static_cast<uint8_t>(LMNK_LACUNA_INTERIOR);
    params.observations[0].confidence_q7 = 100U;

    lmnk_kernel_step_decision_t dec = lmnk_kernel_step_decision_init();
    LMNK_CHECK(lmnk_kernel_step(&topo, &policy, &state, &params, &holder.pulse, &dec) == LMNK_OK);
    LMNK_CHECK(holder.pulse.epoch_id == 1U);
    LMNK_CHECK(LMNK_PULSE_STATE_LACUNA(holder.pulse.state_code) == LMNK_LACUNA_INTERIOR);
    LMNK_CHECK(LMNK_PULSE_STATE_CLEARANCE(holder.pulse.state_code) == LMNK_CLEARANCE_OBSERVED);
    LMNK_CHECK((dec.decision_flags & LMNK_DECISION_FLAG_EARLY_NOMINAL_RETURN) != 0U);
    LMNK_CHECK((dec.decision_flags & LMNK_DECISION_FLAG_BYPASS_OK) != 0U);
    LMNK_CHECK((holder.pulse.pulse_flags & LMNK_PULSE_FLAG_NOMINAL_RETURN) != 0U);
    for (size_t i = 0U; i < sizeof(holder.pulse.reserved); ++i) {
        LMNK_CHECK(holder.pulse.reserved[i] == 0U);
    }
    LMNK_CHECK(dec.reserved[0] == 0U && dec.reserved[1] == 0U && dec.reserved[2] == 0U &&
               dec.reserved_tail == 0ULL);

    // 1B. Strict reserved == 0 check rejects non-zero reserved bytes without mutating state.
    lmnk_kernel_step_params_t bad_res = params;
    bad_res.scope.reserved = 1U;
    LMNK_CHECK(lmnk_kernel_step(&topo, &policy, &state, &bad_res, &holder.pulse, &dec) ==
               LMNK_ERR_INVALID_ARGUMENT);
    LMNK_CHECK(state.epoch_id == 1U);

    // 1C. Policy validation error returns LMNK_ERR_POLICY_INVALID (-14) without mutating state.
    lmnk_kernel_policy_t bad_pol = policy;
    bad_pol.bound_spec.ema_shift = 0U;
    LMNK_CHECK(lmnk_kernel_step(&topo, &bad_pol, &state, &params, &holder.pulse, &dec) ==
               LMNK_ERR_POLICY_INVALID);
    LMNK_CHECK(state.epoch_id == 1U);

    // 2. Untrusted exterior signal on secret + egress lane triggers TAINTED_EGRESS_TRIAD veto.
    params.scope = {0x0001U, 0x0003U, 0x0004U, 0U};
    params.lane_scores_q7[1] = 120U;
    params.observations[1].lacuna_code = static_cast<uint8_t>(LMNK_LACUNA_EXTERIOR);
    params.observations[1].policy_tag = static_cast<uint8_t>(LMNK_POLICY_TAG_UNTRUSTED_IN);
    params.observations[1].confidence_q7 = 96U;
    LMNK_CHECK(lmnk_kernel_step(&topo, &policy, &state, &params, &holder.pulse, &dec) == LMNK_OK);
    LMNK_CHECK(holder.pulse.epoch_id == 2U);
    LMNK_CHECK((holder.pulse.selected_port_mask & 0x0004U) == 0U);
    LMNK_CHECK(dec.primary_lane == 0U);

    // 3. External fault latches fail-closed fault pulse (with NULL optional decision_out).
    params.external_fault = 1U;
    LMNK_CHECK(lmnk_kernel_step(&topo, &policy, &state, &params, &holder.pulse, nullptr) ==
               LMNK_OK);
    LMNK_CHECK((holder.pulse.pulse_flags & LMNK_PULSE_FLAG_FAULT) != 0U);
    LMNK_CHECK(holder.pulse.trigger_code == LMNK_PULSE_TRIGGER_FAULT);

    // 4. Minimal 24 B public-default evaluation + Case B Prefix-Compat input + secret rejection.
    struct ExtendedPublicParams {
        lmnk_public_eval_params_t base;
        uint8_t future_tail[8];
    };
    ExtendedPublicParams pub{};
    pub.base.struct_size = static_cast<uint32_t>(sizeof(pub));
    pub.base.locality_sig = 0x11223344U;
    pub.base.raw_lanes4 = LMNK_PACK_LANES4(LMNK_LACUNA_INTERIOR, LMNK_LACUNA_EXTERIOR,
                                           LMNK_LACUNA_UNOBSERVED, LMNK_LACUNA_UNOBSERVED);
    pub.base.active_mask = 0x03U;
    pub.base.confidence_q7 = 100U;
    LMNK_CHECK(lmnk_eval_public_default(&pub.base, &holder.pulse) == LMNK_OK);
    LMNK_CHECK(LMNK_PULSE_STATE_LACUNA(holder.pulse.state_code) == LMNK_LACUNA_EXTERIOR);

    // Gapped position-preserving lane 1 accepted under matching active_mask = 0b0010, rejected
    // under 0b0001 and upper-bit mask 0x10.
    lmnk_public_eval_params_t gap_pub{};
    gap_pub.struct_size = static_cast<uint32_t>(sizeof(gap_pub));
    gap_pub.raw_lanes4 = LMNK_PACK_LANES4(LMNK_LACUNA_UNOBSERVED, LMNK_LACUNA_INTERIOR,
                                          LMNK_LACUNA_UNOBSERVED, LMNK_LACUNA_UNOBSERVED);
    gap_pub.active_mask = 0x02U;
    gap_pub.confidence_q7 = 100U;
    LMNK_CHECK(lmnk_eval_public_default(&gap_pub, &holder.pulse) == LMNK_OK);
    LMNK_CHECK(LMNK_PULSE_STATE_LACUNA(holder.pulse.state_code) == LMNK_LACUNA_INTERIOR);
    gap_pub.active_mask = 0x01U;
    LMNK_CHECK(lmnk_eval_public_default(&gap_pub, &holder.pulse) == LMNK_ERR_INVALID_ARGUMENT);
    gap_pub.active_mask = 0x12U;
    LMNK_CHECK(lmnk_eval_public_default(&gap_pub, &holder.pulse) == LMNK_ERR_INVALID_ARGUMENT);

    // Non-zero Case B tail rejected fail-closed.
    pub.future_tail[3] = 1U;
    LMNK_CHECK(lmnk_eval_public_default(&pub.base, &holder.pulse) == LMNK_ERR_INVALID_ARGUMENT);
    pub.future_tail[3] = 0U;

    // Confidential tag fails with LOCAL_CONTAMINATION; non-zero reserved fails with
    // INVALID_ARGUMENT.
    pub.base.policy_tag = static_cast<uint8_t>(LMNK_POLICY_TAG_SECRET);
    LMNK_CHECK(lmnk_eval_public_default(&pub.base, &holder.pulse) == LMNK_ERR_LOCAL_CONTAMINATION);
    pub.base.policy_tag = 0U;
    pub.base.reserved[0] = 1U;
    LMNK_CHECK(lmnk_eval_public_default(&pub.base, &holder.pulse) == LMNK_ERR_INVALID_ARGUMENT);
    pub.base.reserved[0] = 0U;
    pub.base.reserved_tail = 1ULL;
    LMNK_CHECK(lmnk_eval_public_default(&pub.base, &holder.pulse) == LMNK_ERR_INVALID_ARGUMENT);
}

void test_lacuna_rule_table() {
    // Place table at an intentionally non-64B-aligned (+8 B) address to verify align(1) freedom.
    alignas(64) struct Non64AlignedTableHolder {
        uint64_t prefix_8b;
        lmnk_lacuna_rule_table_t table;
    } holder{};
    LMNK_CHECK((reinterpret_cast<std::uintptr_t>(&holder.table) % 64U) == 8U);
    holder.table = build_lossless_join_table();

    LMNK_CHECK(lmnk_lacuna_table_validate(&holder.table) == LMNK_OK);

    uint8_t out = 0xFFU;
    const uint8_t lanes_ie = LMNK_PACK_LANES4(LMNK_LACUNA_INTERIOR, LMNK_LACUNA_EXTERIOR,
                                              LMNK_LACUNA_UNOBSERVED, LMNK_LACUNA_UNOBSERVED);
    LMNK_CHECK(lmnk_lacuna_table_eval(&holder.table, lanes_ie, 0x03U, &out) == LMNK_OK);
    LMNK_CHECK(out == LMNK_LACUNA_EXTERIOR);

    // 4 mandatory active_mask boundary cases:
    // (1) active_mask=0, raw=0 -> valid Arity-0 Unobserved.
    LMNK_CHECK(lmnk_lacuna_table_eval(&holder.table, 0U, 0U, &out) == LMNK_OK);
    LMNK_CHECK(out == LMNK_LACUNA_UNOBSERVED);
    // (2) active_mask=0, raw!=0 -> fail-closed without mutating `out`.
    LMNK_CHECK(lmnk_lacuna_table_eval(&holder.table, lanes_ie, 0U, &out) ==
               LMNK_ERR_INVALID_ARGUMENT);
    LMNK_CHECK(out == LMNK_LACUNA_UNOBSERVED);
    // (3) upper bits in active_mask -> fail-closed.
    LMNK_CHECK(lmnk_lacuna_table_eval(&holder.table, 0U, 0x10U, &out) == LMNK_ERR_INVALID_ARGUMENT);
    // (4) gapped (U, I, U, U): legal under 0b0010, rejected under 0b0001.
    const uint8_t gapped = LMNK_PACK_LANES4(LMNK_LACUNA_UNOBSERVED, LMNK_LACUNA_INTERIOR,
                                            LMNK_LACUNA_UNOBSERVED, LMNK_LACUNA_UNOBSERVED);
    LMNK_CHECK(lmnk_lacuna_table_eval(&holder.table, gapped, 0x02U, &out) == LMNK_OK);
    LMNK_CHECK(out == LMNK_LACUNA_INTERIOR);
    LMNK_CHECK(lmnk_lacuna_table_eval(&holder.table, gapped, 0x01U, &out) ==
               LMNK_ERR_INVALID_ARGUMENT);
    LMNK_CHECK(out == LMNK_LACUNA_INTERIOR);

    // Corrupting entry `lanes_ie` to illegal `Interior` fails O(1) eval even without validate().
    lmnk_lacuna_rule_table_t broken = holder.table;
    const uint32_t b_idx = lanes_ie >> 2U;
    const uint32_t shift = (lanes_ie & 0x03U) << 1U;
    broken.packed[b_idx] =
        static_cast<uint8_t>((broken.packed[b_idx] & ~(0x03U << shift)) | (1U << shift));
    LMNK_CHECK(lmnk_lacuna_table_eval(&broken, lanes_ie, 0x03U, &out) == LMNK_ERR_INVALID_STATE);

    // Apply RejectFilter: mask `lanes_ie` down to Unobserved.
    lmnk_reject_filter_t filter{};
    filter.packed[b_idx] = static_cast<uint8_t>(LMNK_REJECT_MASK_UNOBSERVED << shift);
    lmnk_lacuna_rule_table_t composed{};
    LMNK_CHECK(lmnk_lacuna_table_apply_reject(&holder.table, &filter, &composed) == LMNK_OK);
    LMNK_CHECK(lmnk_lacuna_table_eval(&composed, lanes_ie, 0x03U, &out) == LMNK_OK);
    LMNK_CHECK(out == LMNK_LACUNA_UNOBSERVED);

    // Overlapping table_out == base rejected fail-closed with LMNK_ERR_POINTER_OVERLAP (-7).
    const lmnk_lacuna_rule_table_t before_overlap = holder.table;
    LMNK_CHECK(lmnk_lacuna_table_apply_reject(&holder.table, &filter, &holder.table) ==
               LMNK_ERR_POINTER_OVERLAP);
    LMNK_CHECK(std::memcmp(&holder.table, &before_overlap, sizeof(before_overlap)) == 0);
}

void test_state_banks() {
    // 1. TraceBank<16> (in-place + forbid_tags filtering)
    lmnk_trace_bank_t tbank{};
    lmnk_trace_bank_step_params_t tp{};
    lmnk_trace_bank_step_result_t tr{};
    tp.struct_size = static_cast<uint32_t>(sizeof(tp));
    tr.struct_size = static_cast<uint32_t>(sizeof(tr));

    tp.op = LMNK_TRACE_OP_INIT;
    LMNK_CHECK(lmnk_trace_bank_step(&tbank, &tp, &tr) == LMNK_OK);
    LMNK_CHECK(tr.active_count == 0U && tr.slot_index == LMNK_NO_SLOT_INDEX);

    tp.op = LMNK_TRACE_OP_DEPOSIT;
    tp.id = 10U;
    tp.locality_sig = 0xAABBCCDDU;
    tp.policy_tag = static_cast<uint8_t>(LMNK_POLICY_TAG_SECRET);
    tp.restrict_mask = static_cast<uint8_t>(LMNK_RESTRICT_PINNED);
    tp.amount_q7 = 60U;
    tp.floor_q7 = 40U;
    LMNK_CHECK(lmnk_trace_bank_step(&tbank, &tp, &tr) == LMNK_OK);
    LMNK_CHECK(tr.active_count == 1U && tr.pinned_count == 1U);

    tp.id = 20U;
    tp.locality_sig = 0x11223344U;
    tp.policy_tag = 0U;
    tp.restrict_mask = 0U;
    tp.amount_q7 = 2U;
    tp.floor_q7 = 0U;
    LMNK_CHECK(lmnk_trace_bank_step(&tbank, &tp, &tr) == LMNK_OK);
    LMNK_CHECK(tr.active_count == 2U);

    tp = {};
    tp.struct_size = static_cast<uint32_t>(sizeof(tp));
    tp.op = LMNK_TRACE_OP_DECAY;
    tp.decay_shift = 2U;
    LMNK_CHECK(lmnk_trace_bank_step(&tbank, &tp, &tr) == LMNK_OK);
    LMNK_CHECK(lmnk_trace_bank_step(&tbank, &tp, &tr) == LMNK_OK);
    LMNK_CHECK(tr.active_count == 1U && tr.reclaimed_count == 1U);

    // Recall with forbid_tags = SECRET excludes slot 10 cleanly.
    tp = {};
    tp.struct_size = static_cast<uint32_t>(sizeof(tp));
    tp.op = LMNK_TRACE_OP_RECALL;
    tp.locality_sig = 0xAABB0000U;
    tp.sig_band_mask = LMNK_FULL_SIG_MASK;
    tp.threshold_q7 = 1U;
    tp.emit_cost_q7 = 30U;
    tp.forbid_tags = static_cast<uint8_t>(LMNK_POLICY_TAG_SECRET);
    LMNK_CHECK(lmnk_trace_bank_step(&tbank, &tp, &tr) == LMNK_OK);
    LMNK_CHECK(tr.found == 0U && tr.slot_index == LMNK_NO_SLOT_INDEX);

    // Recall without forbid_tags finds and consumes slot 10.
    tp.forbid_tags = 0U;
    LMNK_CHECK(lmnk_trace_bank_step(&tbank, &tp, &tr) == LMNK_OK);
    LMNK_CHECK(tr.found == 1U && tr.id == 10U && tr.emitted_q7 == 60U && tr.matched_bands == 2U);
    LMNK_CHECK(tr.reserved[0] == 0U && tr.reserved[1] == 0U && tr.reserved[2] == 0U);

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
    LMNK_CHECK(bsum.any_ceiling_or_fault == 1U && bsum.bottleneck_axis == 1U &&
               bsum.permit_irreversible == 0U);
    LMNK_CHECK(bsum.reserved[0] == 0U && bsum.reserved[1] == 0U && bsum.reserved[2] == 0U);
}

void test_container() {
    const uint8_t payload_state[20] = {1,  2,  3,  4,  5,  6,  7,  8,  9,  10,
                                       11, 12, 13, 14, 15, 16, 17, 18, 19, 20};
    const uint8_t payload_b3[32] = {0xAA, 0xBB, 0xCC, 0xDD, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12,
                                    13,   14,   15,   16,   1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};

    lmnk_section_input_t sections[2]{};
    sections[0] = {payload_state, sizeof(payload_state),
                   static_cast<uint16_t>(LMNK_SECTION_KERNEL_STATE), 0U, 0U};
    sections[1] = {payload_b3, sizeof(payload_b3), static_cast<uint16_t>(LMNK_SECTION_CONTENT_HASH),
                   0U, 0U};

    lmnk_container_write_params_t wp = lmnk_container_write_params_init();
    wp.container_flags = LMNK_CONTAINER_FLAG_SNAPSHOT;
    wp.topology_crc32 = 0x12345678U;
    wp.profile_kind = static_cast<uint16_t>(LMNK_CONTAINER_PROFILE_STATE);
    wp.format_minor = 0U;
    wp.domain_tag = 0ULL;

    // profile_kind == 0, undefined upstream 5..=0x7FFF fail closed; format_minor != 0 returns
    // VERSION_MISMATCH.
    lmnk_container_write_params_t bad_wp = wp;
    size_t required = 0U;
    const uint16_t bad_profiles[4] = {0U, 5U, 6U, 0x7FFFU};
    for (size_t i = 0U; i < 4U; ++i) {
        bad_wp.profile_kind = bad_profiles[i];
        LMNK_CHECK(lmnk_container_write(&bad_wp, sections, 2U, nullptr, 0U, &required) ==
                   LMNK_ERR_INVALID_ARGUMENT);
    }
    bad_wp.profile_kind = static_cast<uint16_t>(LMNK_CONTAINER_PROFILE_STATE);
    bad_wp.format_minor = 1U;
    LMNK_CHECK(lmnk_container_write(&bad_wp, sections, 2U, nullptr, 0U, &required) ==
               LMNK_ERR_VERSION_MISMATCH);

    // Size-query protocol: NULL out_buf with out_capacity == 0 returns LMNK_OK and exact required
    // size.
    LMNK_CHECK(lmnk_container_write(&wp, sections, 2U, nullptr, 0U, &required) == LMNK_OK);
    LMNK_CHECK(required == 256U);

    // NULL out_buf with non-zero out_capacity is rejected with NULL_POINTER leaving *out_written
    // unchanged.
    size_t written_sentinel = 0xBEEFU;
    LMNK_CHECK(lmnk_container_write(&wp, sections, 2U, nullptr, 64U, &written_sentinel) ==
               LMNK_ERR_NULL_POINTER);
    LMNK_CHECK(written_sentinel == 0xBEEFU);

    // Non-NULL undersized buffer returns LMNK_ERR_BUFFER_TOO_SMALL leaving BOTH out_buf and
    // *out_written untouched.
    uint8_t small_buf[64];
    std::memset(small_buf, 0x5A, sizeof(small_buf));
    uint8_t small_before[64];
    std::memcpy(small_before, small_buf, sizeof(small_buf));
    LMNK_CHECK(lmnk_container_write(&wp, sections, 2U, small_buf, sizeof(small_buf),
                                    &written_sentinel) == LMNK_ERR_BUFFER_TOO_SMALL);
    LMNK_CHECK(written_sentinel == 0xBEEFU);
    LMNK_CHECK(std::memcmp(small_buf, small_before, sizeof(small_buf)) == 0);

    uint8_t buf[512]{};
    size_t written = 0U;
    LMNK_CHECK(lmnk_container_write(&wp, sections, 2U, buf, sizeof(buf), &written) == LMNK_OK);
    LMNK_CHECK(written == required);

    lmnk_container_verify_report_t rep = lmnk_container_verify_report_init();
    LMNK_CHECK(lmnk_container_verify(buf, written, &rep) == LMNK_OK);
    LMNK_CHECK(rep.signature == LMNK_CONTAINER_SIGNATURE);
    LMNK_CHECK(rep.version == LMNK_CONTAINER_FORMAT_VERSION);
    LMNK_CHECK(rep.profile_kind == LMNK_CONTAINER_PROFILE_STATE);
    LMNK_CHECK(rep.format_minor == 0U);
    LMNK_CHECK(rep.domain_tag == 0ULL);
    LMNK_CHECK(rep.section_count == 2U);
    LMNK_CHECK(rep.section_table_crc32 != 0U);
    LMNK_CHECK(rep.total_size == written);
    LMNK_CHECK(rep.reserved[0] == 0U && rep.reserved[1] == 0U && rep.reserved[2] == 0U &&
               rep.reserved[3] == 0U && rep.reserved_tail == 0ULL);

    lmnk_container_section_view_t view = lmnk_container_section_view_init();
    LMNK_CHECK(lmnk_container_find_section(buf, written,
                                           static_cast<uint16_t>(LMNK_SECTION_CONTENT_HASH),
                                           &view) == LMNK_OK);
    LMNK_CHECK((view.offset % 64U) == 0U);
    LMNK_CHECK(view.payload_len == sizeof(payload_b3));
    LMNK_CHECK(view.reserved_tail == 0ULL);
    LMNK_CHECK(std::memcmp(buf + view.offset, payload_b3, view.payload_len) == 0);

    // Absent section returns LMNK_ERR_NOT_FOUND and leaves `view` completely unchanged.
    const lmnk_container_section_view_t view_before = view;
    LMNK_CHECK(lmnk_container_find_section(buf, written,
                                           static_cast<uint16_t>(LMNK_SECTION_TRACE_BANK),
                                           &view) == LMNK_ERR_NOT_FOUND);
    LMNK_CHECK(std::memcmp(&view, &view_before, sizeof(view)) == 0);

    // 1-bit tamper inside section-table flags (offset 66) is caught at Lv.2 via
    // section_table_crc32.
    uint8_t bad_flags[512]{};
    std::memcpy(bad_flags, buf, written);
    bad_flags[66] ^= 0x01U;
    LMNK_CHECK(lmnk_container_verify(bad_flags, written, &rep) == LMNK_ERR_CONTAINER_CORRUPTED);

    // 1-bit tamper inside section payload is rejected via IEEE 802.3 CRC32.
    buf[128] ^= 0x01U;
    LMNK_CHECK(lmnk_container_verify(buf, written, &rep) == LMNK_ERR_CONTAINER_CORRUPTED);

    // LOCAL + PORTABLE_PACKAGE double hard-reject.
    wp.container_flags = LMNK_CONTAINER_FLAG_LOCAL | LMNK_CONTAINER_FLAG_PORTABLE_PACKAGE;
    LMNK_CHECK(lmnk_container_write(&wp, sections, 2U, buf, sizeof(buf), &written) ==
               LMNK_ERR_LOCAL_CONTAMINATION);

    // Trace (3) and Base (4) profiles round-trip cleanly; undefined profile 5 fails closed.
    wp.container_flags = LMNK_CONTAINER_FLAG_SNAPSHOT;
    wp.profile_kind = static_cast<uint16_t>(LMNK_CONTAINER_PROFILE_TRACE);
    LMNK_CHECK(lmnk_container_write(&wp, sections, 2U, buf, sizeof(buf), &written) == LMNK_OK);
    LMNK_CHECK(lmnk_container_verify(buf, written, &rep) == LMNK_OK);
    LMNK_CHECK(rep.profile_kind == static_cast<uint16_t>(LMNK_CONTAINER_PROFILE_TRACE));
    wp.profile_kind = static_cast<uint16_t>(LMNK_CONTAINER_PROFILE_BASE);
    LMNK_CHECK(lmnk_container_write(&wp, sections, 2U, buf, sizeof(buf), &written) == LMNK_OK);
    LMNK_CHECK(lmnk_container_verify(buf, written, &rep) == LMNK_OK);
    LMNK_CHECK(rep.profile_kind == static_cast<uint16_t>(LMNK_CONTAINER_PROFILE_BASE));
    wp.profile_kind = 5U;
    LMNK_CHECK(lmnk_container_write(&wp, sections, 2U, buf, sizeof(buf), &written) ==
               LMNK_ERR_INVALID_ARGUMENT);
}

void test_shadow_select_best() {
    // 1. active_mask == 0 -> Skip.
    lmnk_shadow_select_params_t params = lmnk_shadow_select_params_init();
    params.zone_mode = static_cast<uint8_t>(LMNK_SHADOW_ZONE_PUBLIC_ONLY);
    lmnk_shadow_verdict_t verdict = lmnk_shadow_verdict_init();
    LMNK_CHECK(lmnk_shadow_select_best(&params, &verdict) == LMNK_OK);
    LMNK_CHECK(verdict.status == LMNK_SHADOW_STATUS_SKIP);
    LMNK_CHECK(verdict.outcome_lacuna == LMNK_LACUNA_UNOBSERVED);
    LMNK_CHECK(verdict.selected_slot == LMNK_SHADOW_NO_SELECTION);
    LMNK_CHECK(verdict.why_rejected_mask == 0U);
    LMNK_CHECK(verdict.reserved_tail == 0ULL);

    // 2. 4-tier tie-break + why_rejected_mask excludes legal runners-up.
    params.active_mask = 0x0FU;
    params.required_mask = 0x01U;
    params.branches[0] = {static_cast<uint8_t>(LMNK_LACUNA_INTERIOR),
                          static_cast<uint8_t>(LMNK_SHADOW_BRANCH_FLAG_BYPASS_OK),
                          0U,
                          50U,
                          100U,
                          0U};
    params.branches[1] = {static_cast<uint8_t>(LMNK_LACUNA_INTERIOR), 0U, 0U, 50U, 200U, 0U};
    params.branches[2] = {static_cast<uint8_t>(LMNK_LACUNA_EXTERIOR), 0U, 0U, 1U, 300U, 0U};
    params.branches[3] = {static_cast<uint8_t>(LMNK_LACUNA_INTERIOR),
                          static_cast<uint8_t>(LMNK_SHADOW_BRANCH_FLAG_MASKED),
                          0U,
                          0U,
                          400U,
                          0U};
    LMNK_CHECK(lmnk_shadow_select_best(&params, &verdict) == LMNK_OK);
    LMNK_CHECK(verdict.status == LMNK_SHADOW_STATUS_EVALUATED);
    LMNK_CHECK(verdict.outcome_lacuna == LMNK_LACUNA_INTERIOR);
    LMNK_CHECK(verdict.selected_slot == 1U);
    LMNK_CHECK(verdict.why_rejected_mask == 0x08U);
    LMNK_CHECK(verdict.selected_cost == 50U);
    LMNK_CHECK(verdict.selected_branch_tag == 200U);

    // 3. Required guard VETOED fails closed to Undefined even when slot 1 is Interior.
    params.branches[0].flags = static_cast<uint8_t>(LMNK_SHADOW_BRANCH_FLAG_VETOED);
    LMNK_CHECK(lmnk_shadow_select_best(&params, &verdict) == LMNK_OK);
    LMNK_CHECK(verdict.status == LMNK_SHADOW_STATUS_UNDEFINED);
    LMNK_CHECK(verdict.outcome_lacuna == LMNK_LACUNA_UNDEFINED);
    LMNK_CHECK(verdict.selected_slot == LMNK_SHADOW_NO_SELECTION);
    LMNK_CHECK(verdict.why_rejected_mask == 0x09U);

    // 4. PublicOnly rejects CONFINED; Confined accepts CONFINED (Nominal on single active slot).
    params = {};
    params.struct_size = static_cast<uint32_t>(sizeof(params));
    params.zone_mode = static_cast<uint8_t>(LMNK_SHADOW_ZONE_PUBLIC_ONLY);
    params.active_mask = 0x02U;
    params.branches[1] = {static_cast<uint8_t>(LMNK_LACUNA_INTERIOR),
                          static_cast<uint8_t>(LMNK_SHADOW_BRANCH_FLAG_CONFINED),
                          0U,
                          7U,
                          777U,
                          0U};
    const lmnk_shadow_verdict_t sentinel = verdict;
    LMNK_CHECK(lmnk_shadow_select_best(&params, &verdict) == LMNK_ERR_LOCAL_CONTAMINATION);
    LMNK_CHECK(std::memcmp(&verdict, &sentinel, sizeof(sentinel)) == 0);

    params.zone_mode = static_cast<uint8_t>(LMNK_SHADOW_ZONE_CONFINED);
    LMNK_CHECK(lmnk_shadow_select_best(&params, &verdict) == LMNK_OK);
    LMNK_CHECK(verdict.status == LMNK_SHADOW_STATUS_NOMINAL);
    LMNK_CHECK(verdict.selected_slot == 1U);
    LMNK_CHECK(verdict.selected_branch_tag == 777U);

    // 5. Mid-array truncation (struct_size < 80 / < 24) fails closed; Case B v1.x extension passes.
    params.struct_size = 76U;
    LMNK_CHECK(lmnk_shadow_select_best(&params, &verdict) == LMNK_ERR_STRUCT_SIZE);
    params.struct_size = static_cast<uint32_t>(sizeof(params));
    verdict.struct_size = 20U;
    LMNK_CHECK(lmnk_shadow_select_best(&params, &verdict) == LMNK_ERR_STRUCT_SIZE);

    struct ExtendedShadowParams {
        lmnk_shadow_select_params_t base;
        uint8_t tail[8];
    };
    struct ExtendedShadowVerdict {
        lmnk_shadow_verdict_t base;
        uint8_t tail[8];
    };
    ExtendedShadowParams ext_p{};
    ext_p.base = params;
    ext_p.base.struct_size = static_cast<uint32_t>(sizeof(ext_p));
    ExtendedShadowVerdict ext_v{};
    std::memset(ext_v.tail, 0xAA, sizeof(ext_v.tail));
    ext_v.base.struct_size = static_cast<uint32_t>(sizeof(ext_v));
    LMNK_CHECK(lmnk_shadow_select_best(&ext_p.base, &ext_v.base) == LMNK_OK);
    LMNK_CHECK(ext_v.base.struct_size == sizeof(lmnk_shadow_verdict_t));
    for (uint8_t b : ext_v.tail) {
        LMNK_CHECK(b == 0U);
    }
    ext_p.tail[0] = 1U;
    LMNK_CHECK(lmnk_shadow_select_best(&ext_p.base, &ext_v.base) == LMNK_ERR_INVALID_ARGUMENT);

    // 6. Conflicting VETOED | MASKED returns LMNK_ERR_POLICY_INVALID (-14).
    verdict.struct_size = static_cast<uint32_t>(sizeof(verdict));
    lmnk_shadow_select_params_t bad_shadow_pol = params;
    bad_shadow_pol.branches[1].flags =
        static_cast<uint8_t>(LMNK_SHADOW_BRANCH_FLAG_VETOED | LMNK_SHADOW_BRANCH_FLAG_MASKED);
    LMNK_CHECK(lmnk_shadow_select_best(&bad_shadow_pol, &verdict) == LMNK_ERR_POLICY_INVALID);

    // 7. Canonical Stage 1 NULL (-2) precedes Stage 3 struct_size (-4) with untouched output.
    lmnk_shadow_verdict_t null_sentinel{};
    std::memset(&null_sentinel, 0xA5, sizeof(null_sentinel));
    null_sentinel.struct_size = 0U;
    const lmnk_shadow_verdict_t null_sentinel_before = null_sentinel;
    LMNK_CHECK(lmnk_shadow_select_best(nullptr, &null_sentinel) == LMNK_ERR_NULL_POINTER);
    LMNK_CHECK(std::memcmp(&null_sentinel, &null_sentinel_before, sizeof(null_sentinel)) == 0);
}

} // namespace

int main() {
    test_handshake_and_prefix_compat();
    test_spatial_kernel_and_natural_alignment();
    test_lacuna_rule_table();
    test_shadow_select_best();
    test_state_banks();
    test_container();
    std::printf("All LiminiKa v0.11.0 C++20 C-ABI smoke tests passed (18 exports, 36 PODs).\n");
    return 0;
}
