// name: ffi/examples/minimal_kernel_example.c
// SPDX-License-Identifier: MIT OR Apache-2.0

/**
 * @file minimal_kernel_example.c
 * @brief Minimal domain-agnostic C11 walkthrough of the LiminiKa v0.10.0 (`0x00000A00`) C-ABI.
 *
 * Demonstrates zero-allocation caller-owned POD execution using `lmnk_*_init()` constructors,
 * `lmnk_topology_finalize`, spatial kernel arbitration, width-4 `Shadow`, and `LMNK` (`0x00000A00`)
 * binary container I/O with pointer-free `24 B` section slicing.
 */

#include <liminika/liminika.h>

#include <inttypes.h>
#include <stdio.h>
#include <string.h>

int main(void) {
    /* 1. Two-step ABI handshake */
    const uint32_t ver_hex = lmnk_abi_version_hex();
    if (ver_hex != LMNK_ABI_VERSION_HEX) {
        fprintf(stderr, "ABI version mismatch: got 0x%08" PRIx32 "\n", ver_hex);
        return 1;
    }

    lmnk_abi_info_t info = lmnk_abi_info_init();
    lmnk_status_t st = lmnk_abi_info(&info);
    if (LMNK_FAILED(st)) {
        fprintf(stderr, "lmnk_abi_info failed: %s\n", lmnk_status_to_string(st));
        return 2;
    }

    /* 2. Minimal 32B public-default evaluation */
    lmnk_public_eval_params_t pub_params = lmnk_public_eval_params_init();
    pub_params.raw_lanes4 = LMNK_PACK_LANES4(LMNK_LACUNA_INTERIOR, LMNK_LACUNA_UNOBSERVED,
                                             LMNK_LACUNA_UNOBSERVED, LMNK_LACUNA_UNOBSERVED);
    pub_params.active_mask = 0x01U;
    pub_params.confidence_q7 = 100U;
    lmnk_boundary_pulse_t pub_pulse = {0};
    st = lmnk_eval_public_default(&pub_params, &pub_pulse);
    if (LMNK_FAILED(st) || LMNK_PULSE_STATE_LACUNA(pub_pulse.state_code) != LMNK_LACUNA_INTERIOR) {
        fprintf(stderr, "lmnk_eval_public_default failed: %s\n", lmnk_status_to_string(st));
        return 3;
    }

    /* 2b. Strict width-4 public Shadow convergence */
    lmnk_shadow_select_params_t shadow_params = lmnk_shadow_select_params_init();
    shadow_params.zone_mode = (uint8_t)LMNK_SHADOW_ZONE_PUBLIC_ONLY;
    shadow_params.active_mask = 0x03U;
    shadow_params.branches[0].lacuna = (uint8_t)LMNK_LACUNA_EXTERIOR;
    shadow_params.branches[0].cost = 10U;
    shadow_params.branches[0].branch_tag = 1U;
    shadow_params.branches[1].lacuna = (uint8_t)LMNK_LACUNA_INTERIOR;
    shadow_params.branches[1].cost = 20U;
    shadow_params.branches[1].branch_tag = 2U;
    lmnk_shadow_verdict_t shadow_verdict = lmnk_shadow_verdict_init();
    st = lmnk_shadow_select_best(&shadow_params, &shadow_verdict);
    if (LMNK_FAILED(st) || shadow_verdict.status != LMNK_SHADOW_STATUS_EVALUATED ||
        shadow_verdict.selected_slot != 1U) {
        fprintf(stderr, "lmnk_shadow_select_best failed: %s\n", lmnk_status_to_string(st));
        return 3;
    }

    /* 3. Build and finalize a flat 2-port, 1-lane topology (no manual bitmask derivation) */
    lmnk_space_topology_t topo = {0};
    topo.port_count = 2U;
    topo.flags = LMNK_TOPOLOGY_FLAG_ALLOW_BYPASS;
    topo.ports[0].policy_tag = (uint8_t)LMNK_POLICY_TAG_PINNED_GUARD;
    topo.ports[0].restrict_mask = (uint8_t)LMNK_RESTRICT_PINNED;
    topo.ports[0].role_flags = (uint8_t)LMNK_PORT_ROLE_ANCHOR;
    topo.lane_count = 1U;
    topo.lanes[0].port_mask = 0x0003U;
    topo.lanes[0].required_mask = 0x0001U;
    topo.lanes[0].base_priority_q7 = 64U;
    topo.lanes[0].lane_flags = (uint8_t)LMNK_LANE_FLAG_BYPASS_OK;
    topo.tag_clauses[0].watch_mask = (uint8_t)LMNK_POLICY_TAG_TAINTED_EGRESS_TRIAD;
    topo.tag_clauses[0].bad_pattern = (uint8_t)LMNK_POLICY_TAG_TAINTED_EGRESS_TRIAD;

    st = lmnk_topology_finalize(&topo);
    if (LMNK_FAILED(st) || topo.valid_port_mask != 0x0003U || topo.pinned_port_mask != 0x0001U) {
        fprintf(stderr, "lmnk_topology_finalize failed: %s\n", lmnk_status_to_string(st));
        return 4;
    }
    st = lmnk_topology_validate(&topo);
    if (LMNK_FAILED(st)) {
        fprintf(stderr, "lmnk_topology_validate failed: %s\n", lmnk_status_to_string(st));
        return 4;
    }

    /* 4. Initialize caller-owned kernel state and execute one single-path step */
    lmnk_kernel_state_t state;
    st = lmnk_kernel_state_init(8192U, 0U, &state);
    if (LMNK_FAILED(st)) {
        fprintf(stderr, "lmnk_kernel_state_init failed: %s\n", lmnk_status_to_string(st));
        return 5;
    }

    lmnk_kernel_policy_t policy = lmnk_kernel_policy_init();
    policy.bound_spec.ceiling_q15 = 24576U;
    policy.bound_spec.floor_q15 = 2048U;
    policy.bound_spec.ema_shift = 3U;
    policy.bound_spec.recovery_q7 = 8U;
    policy.bound_spec.min_headroom_q7 = 32U;
    policy.residual.mode = (uint8_t)LMNK_KERNEL_MODE_STRICT;
    policy.residual.decay_shift = 2U;
    policy.residual.emit_cost_q7 = 16U;
    policy.contact_lens.channel_mask = (uint16_t)LMNK_FULL_CHANNEL_MASK;
    policy.junction_policy.tag_clauses[0].watch_mask =
        (uint8_t)LMNK_POLICY_TAG_TAINTED_EGRESS_TRIAD;
    policy.junction_policy.tag_clauses[0].bad_pattern =
        (uint8_t)LMNK_POLICY_TAG_TAINTED_EGRESS_TRIAD;
    policy.step_budget_limit = 4U;

    lmnk_kernel_step_params_t params = lmnk_kernel_step_params_init();
    params.scope.focal_mask = 0x0001U;
    params.scope.read_mask = 0x0001U;
    params.scope.write_mask = 0x0002U;
    params.load_sample_q15 = 8192U;
    params.observations[0].lacuna_code = (uint8_t)LMNK_LACUNA_INTERIOR;
    params.observations[0].confidence_q7 = 100U;

    lmnk_boundary_pulse_t pulse = {0};
    lmnk_kernel_step_decision_t decision = lmnk_kernel_step_decision_init();

    st = lmnk_kernel_step(&topo, &policy, &state, &params, &pulse, &decision);
    if (LMNK_FAILED(st) ||
        (decision.decision_flags & LMNK_DECISION_FLAG_EARLY_NOMINAL_RETURN) == 0U ||
        pulse.epoch_id != 1U) {
        fprintf(stderr, "lmnk_kernel_step failed: %s\n", lmnk_status_to_string(st));
        return 6;
    }

    /* 5. Query exact container size (LMNK_OK), pack kernel state, verify, and slice section */
    uint8_t state_bytes[sizeof(lmnk_kernel_state_t)];
    memcpy(state_bytes, &state, sizeof(state_bytes));

    lmnk_section_input_t section = {0};
    section.payload = state_bytes;
    section.payload_len = sizeof(state_bytes);
    section.kind = (uint16_t)LMNK_SECTION_KERNEL_STATE;

    lmnk_container_write_params_t write_params = lmnk_container_write_params_init();
    write_params.container_flags = LMNK_CONTAINER_FLAG_SNAPSHOT | LMNK_CONTAINER_FLAG_LOCAL;
    write_params.profile_kind = (uint16_t)LMNK_CONTAINER_PROFILE_STATE;
    write_params.timestamp_epoch_sec = 0ULL;

    size_t required = 0U;
    st = lmnk_container_write(&write_params, &section, 1U, NULL, 0U, &required);
    if (LMNK_FAILED(st) || required == 0U || required > 256U) {
        fprintf(stderr, "lmnk_container_write size query failed: %s\n", lmnk_status_to_string(st));
        return 7;
    }

    uint8_t container_buf[256];
    size_t written = 0U;
    st = lmnk_container_write(&write_params, &section, 1U, container_buf, sizeof(container_buf),
                              &written);
    if (LMNK_FAILED(st) || written != required) {
        fprintf(stderr, "lmnk_container_write failed: %s\n", lmnk_status_to_string(st));
        return 7;
    }

    lmnk_container_verify_report_t report = lmnk_container_verify_report_init();
    st = lmnk_container_verify(container_buf, written, &report);
    if (LMNK_FAILED(st) || report.section_count != 1U || report.is_local != 1U) {
        fprintf(stderr, "lmnk_container_verify failed: %s\n", lmnk_status_to_string(st));
        return 8;
    }

    lmnk_container_section_view_t view = lmnk_container_section_view_init();
    st = lmnk_container_find_section(container_buf, written, (uint16_t)LMNK_SECTION_KERNEL_STATE,
                                     &view);
    if (LMNK_FAILED(st) || view.payload_len != sizeof(state_bytes) ||
        memcmp(container_buf + view.offset, state_bytes, view.payload_len) != 0) {
        fprintf(stderr, "lmnk_container_find_section failed: %s\n", lmnk_status_to_string(st));
        return 9;
    }

    printf("LiminiKa C-ABI v%s example passed (epoch=%" PRIu32 ", nominal=%u, container=%zu B).\n",
           lmnk_abi_version_string(), pulse.epoch_id,
           (unsigned)((decision.decision_flags & LMNK_DECISION_FLAG_EARLY_NOMINAL_RETURN) != 0U),
           written);
    return 0;
}
