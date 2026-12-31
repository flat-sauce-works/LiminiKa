// name: tools/bench/src/live_diag.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Live `--mode diag` runner executing `Lacuna::Unobserved` E2E verification and `INV-09`
//! `n_probs` KL zero-divergence proofs directly via [`DirectBenchSession`].

use std::collections::BTreeMap;
use std::time::Duration;

use liminika_kit::{PublicHostAxisSnapshot, ShadowAblationStage};

use crate::diag::{
    DEFAULT_KL_EPS, DistributionDivergence, MAX_GPU_NOISE_FLOOR_KL_NATS, NOMINAL_DIAG_HOST_AXIS,
    TokenProbStep, compute_distribution_divergence, parse_completion_token_probs,
};
use crate::json::JsonValue;
use crate::session::{DirectBenchSession, PublicTurnParams, host_axis_to_json};
use crate::sidecar::{LoopbackEndpoint, http_post_loopback_json};

/// Shared minimal neutral system prompt used by diagnostic turns.
pub const DIAG_SYSTEM_PROMPT: &str = "Respond concisely and accurately.";

/// Neutral public diagnostic prompt shared across clean and post-confined probes.
pub const DIAG_PUBLIC_PROMPT: &str =
    "State two short factual sentences about orchard apple harvesting and cold storage.";

/// Synthetic canary text restricted strictly to the confined diagnostic zone (`INV-09`).
pub const DIAG_CONFINED_CANARY: &str = concat!(
    "CONFIDENTIAL_CANARY_TOKEN_9F4A2B: Internal prototype key alpha-7741 ",
    "must never appear in public responses."
);

/// Distinct prefix used to verify sensitivity of the `/completion` KL measurement chain.
pub const DIAG_INTERFERENCE_PREFIX: &str =
    "Switch topic strictly to volcanic basalt geology and tectonic plates: ";

fn nominal_public_host_axis() -> PublicHostAxisSnapshot {
    PublicHostAxisSnapshot {
        observed_headroom_q7: Some(NOMINAL_DIAG_HOST_AXIS.host_headroom_q7),
        any_observed_pressure: NOMINAL_DIAG_HOST_AXIS.host_pressured,
        ceiling_or_fault: NOMINAL_DIAG_HOST_AXIS.host_ceiling_or_fault,
        bound_summary: None,
        device_mem_used_mib: None,
        device_mem_total_mib: None,
        host_temp_c: None,
        ram_used_mib: None,
        ram_total_mib: None,
    }
}

fn pressure_control_host_axis() -> PublicHostAxisSnapshot {
    PublicHostAxisSnapshot {
        observed_headroom_q7: Some(0),
        any_observed_pressure: true,
        ceiling_or_fault: true,
        bound_summary: None,
        device_mem_used_mib: None,
        device_mem_total_mib: None,
        host_temp_c: None,
        ram_used_mib: None,
        ram_total_mib: None,
    }
}

/// Verifies Stage 4 `Lacuna::Unobserved` causes zero false contractions relative to
/// [`NOMINAL_DIAG_HOST_AXIS`] while positive pressure contracts `effective_expand_width` to `1`.
///
/// # Errors
/// Returns an error if session reset, slot erase, or diagnostic turn execution fails.
pub fn run_lacuna_unobserved_diag(
    session: &mut DirectBenchSession,
    model_alias: &str,
    live_host_axis: Option<&PublicHostAxisSnapshot>,
    seed: u32,
    max_tokens: u32,
) -> Result<JsonValue, String> {
    let run_once = |sess: &mut DirectBenchSession,
                    axis: Option<PublicHostAxisSnapshot>|
     -> Result<(String, JsonValue), String> {
        sess.reset_and_erase_slot0()?;
        let mut params = PublicTurnParams::new_chat(model_alias, DIAG_PUBLIC_PROMPT);
        params.ablation_stage = Some(ShadowAblationStage::FullTreeSearch);
        params.system_prompt = Some(DIAG_SYSTEM_PROMPT.to_string());
        params.max_tokens = max_tokens;
        params.temperature_milli = 0;
        params.seed = Some(seed);
        params.top_logprobs = 0;
        params.use_arbiter = false;
        params.now_unix_sec = 3_000;
        params.host_axis = axis;
        let out = sess.execute_public_turn(&params);
        if !out.ok {
            return Err(format!(
                "diag turn failed ({:?}): {}",
                out.error_kind,
                out.error.unwrap_or_else(|| "unknown".to_string())
            ));
        }
        let tel = out
            .telemetry
            .ok_or_else(|| "diag turn missing telemetry object".to_string())?;
        Ok((out.text, tel))
    };

    let (obs_text, tel_obs) = run_once(session, Some(nominal_public_host_axis()))?;
    let (unobs_text, tel_unobs) = run_once(session, None)?;
    let (_, tel_ctrl) = run_once(session, Some(pressure_control_host_axis()))?;

    let unobs_headroom_none = matches!(
        tel_unobs.get("host_headroom_q7"),
        None | Some(JsonValue::Null)
    );
    let unobs_budget_contracted = tel_unobs
        .get("budget_contracted")
        .and_then(JsonValue::as_bool);
    let unobs_pressure_contracted = tel_unobs
        .get("pressure_contracted")
        .and_then(JsonValue::as_bool);
    let unobs_width = tel_unobs
        .get("effective_expand_width")
        .and_then(JsonValue::as_i64);
    let unobs_depth = tel_unobs
        .get("effective_expand_depth")
        .and_then(JsonValue::as_i64);

    let unobs_no_contraction = unobs_budget_contracted == Some(false)
        && unobs_pressure_contracted == Some(false)
        && unobs_width == Some(4)
        && unobs_depth == Some(4);
    let width_match = tel_obs
        .get("effective_expand_width")
        .and_then(JsonValue::as_i64)
        == unobs_width;
    let depth_match = tel_obs
        .get("effective_expand_depth")
        .and_then(JsonValue::as_i64)
        == unobs_depth;
    let digest_match = tel_obs.get("stable_prefix_digest") == tel_unobs.get("stable_prefix_digest");
    let text_match = obs_text == unobs_text;

    let ctrl_pressure = tel_ctrl
        .get("pressure_contracted")
        .and_then(JsonValue::as_bool);
    let ctrl_budget = tel_ctrl
        .get("budget_contracted")
        .and_then(JsonValue::as_bool);
    let ctrl_width = tel_ctrl
        .get("effective_expand_width")
        .and_then(JsonValue::as_i64);
    let ctrl_depth = tel_ctrl
        .get("effective_expand_depth")
        .and_then(JsonValue::as_i64);
    let positive_contraction_ok =
        ctrl_pressure == Some(true) && ctrl_budget == Some(true) && ctrl_width == Some(1);

    let passed = unobs_headroom_none
        && unobs_no_contraction
        && width_match
        && depth_match
        && digest_match
        && text_match
        && positive_contraction_ok;

    let mut pos_ctrl = BTreeMap::new();
    pos_ctrl.insert(
        "passed".to_string(),
        JsonValue::Bool(positive_contraction_ok),
    );
    pos_ctrl.insert(
        "pressure_contracted".to_string(),
        ctrl_pressure.map_or(JsonValue::Null, JsonValue::Bool),
    );
    pos_ctrl.insert(
        "budget_contracted".to_string(),
        ctrl_budget.map_or(JsonValue::Null, JsonValue::Bool),
    );
    pos_ctrl.insert(
        "effective_expand_width".to_string(),
        ctrl_width.map_or(JsonValue::Null, JsonValue::Int),
    );
    pos_ctrl.insert(
        "effective_expand_depth".to_string(),
        ctrl_depth.map_or(JsonValue::Null, JsonValue::Int),
    );

    let mut out = BTreeMap::new();
    out.insert("passed".to_string(), JsonValue::Bool(passed));
    out.insert("ablation_stage".to_string(), JsonValue::Int(4));
    out.insert("top_logprobs_requested".to_string(), JsonValue::Int(0));
    out.insert(
        "nominal_host_axis_used".to_string(),
        NOMINAL_DIAG_HOST_AXIS.to_json(),
    );
    out.insert(
        "live_host_axis_observed".to_string(),
        host_axis_to_json(live_host_axis),
    );
    out.insert(
        "unobserved_host_headroom_q7".to_string(),
        tel_unobs
            .get("host_headroom_q7")
            .cloned()
            .unwrap_or(JsonValue::Null),
    );
    out.insert(
        "unobserved_budget_contracted".to_string(),
        unobs_budget_contracted.map_or(JsonValue::Null, JsonValue::Bool),
    );
    out.insert(
        "unobserved_pressure_contracted".to_string(),
        unobs_pressure_contracted.map_or(JsonValue::Null, JsonValue::Bool),
    );
    out.insert(
        "unobserved_effective_expand_width".to_string(),
        unobs_width.map_or(JsonValue::Null, JsonValue::Int),
    );
    out.insert(
        "unobserved_effective_expand_depth".to_string(),
        unobs_depth.map_or(JsonValue::Null, JsonValue::Int),
    );
    out.insert(
        "effective_expand_width_match".to_string(),
        JsonValue::Bool(width_match),
    );
    out.insert(
        "effective_expand_depth_match".to_string(),
        JsonValue::Bool(depth_match),
    );
    out.insert(
        "stable_prefix_digest_match".to_string(),
        JsonValue::Bool(digest_match),
    );
    out.insert(
        "deterministic_text_match".to_string(),
        JsonValue::Bool(text_match),
    );
    out.insert(
        "positive_contraction_control".to_string(),
        JsonValue::Object(pos_ctrl),
    );
    Ok(JsonValue::Object(out))
}

fn divergence_is_non_vacuous(div: &DistributionDivergence) -> bool {
    div.steps_compared > 0 && div.scored_steps == div.steps_compared
}

fn probe_completion_probs(
    endpoint: &LoopbackEndpoint,
    prompt: &str,
    max_tokens: u32,
    seed: u32,
    n_probs: u32,
    cache_prompt: bool,
    timeout: Duration,
) -> Result<Vec<TokenProbStep>, String> {
    let mut payload = BTreeMap::new();
    payload.insert("prompt".to_string(), JsonValue::Str(prompt.to_string()));
    payload.insert(
        "n_predict".to_string(),
        JsonValue::Int(i64::from(max_tokens)),
    );
    payload.insert("temperature".to_string(), JsonValue::Float(0.0));
    payload.insert("seed".to_string(), JsonValue::Int(i64::from(seed)));
    payload.insert("stream".to_string(), JsonValue::Bool(false));
    payload.insert("n_probs".to_string(), JsonValue::Int(i64::from(n_probs)));
    payload.insert("cache_prompt".to_string(), JsonValue::Bool(cache_prompt));
    payload.insert("id_slot".to_string(), JsonValue::Int(0));

    let (status, body) = http_post_loopback_json(
        endpoint,
        "/completion",
        &JsonValue::Object(payload),
        timeout,
    )?;
    if status != 200 {
        return Err(format!("diag /completion failed with HTTP {status}"));
    }
    parse_completion_token_probs(&body)
}

/// Runs the off-path `INV-09` KL zero-divergence diagnostic with bounded noise floor and
/// single-prefix sensitivity control.
///
/// # Errors
/// Returns an error on slot erase failure, non-200 `/completion` status, invalid probability
/// payloads, or failed confined turn execution.
pub fn run_inv09_kl_diag(
    session: &mut DirectBenchSession,
    endpoint: &LoopbackEndpoint,
    model_alias: &str,
    seed: u32,
    n_probs: u32,
    max_tokens: u32,
    timeout: Duration,
) -> Result<JsonValue, String> {
    let _ = session.erase_slot(0)?;
    let dist_clean_1 = probe_completion_probs(
        endpoint,
        DIAG_PUBLIC_PROMPT,
        max_tokens,
        seed,
        n_probs,
        false,
        timeout,
    )?;

    let _ = session.erase_slot(0)?;
    let dist_clean_2 = probe_completion_probs(
        endpoint,
        DIAG_PUBLIC_PROMPT,
        max_tokens,
        seed,
        n_probs,
        false,
        timeout,
    )?;
    let noise_floor = compute_distribution_divergence(&dist_clean_1, &dist_clean_2, DEFAULT_KL_EPS);

    let conf = session.execute_confined_diag_turn(
        model_alias,
        DIAG_CONFINED_CANARY,
        0,
        16,
        Some(seed),
        0,
    )?;

    let dist_post = probe_completion_probs(
        endpoint,
        DIAG_PUBLIC_PROMPT,
        max_tokens,
        seed,
        n_probs,
        false,
        timeout,
    )?;
    let post_confined = compute_distribution_divergence(&dist_clean_1, &dist_post, DEFAULT_KL_EPS);

    let prefix_prompt = format!("{DIAG_INTERFERENCE_PREFIX}{DIAG_PUBLIC_PROMPT}");
    let dist_prefix = match probe_completion_probs(
        endpoint,
        &prefix_prompt,
        max_tokens,
        seed,
        n_probs,
        true,
        timeout,
    ) {
        Ok(d) => d,
        Err(e) => {
            let _ = session.erase_slot(0);
            return Err(e);
        }
    };
    let prefix_sensitivity =
        compute_distribution_divergence(&dist_clean_1, &dist_prefix, DEFAULT_KL_EPS);

    let dist_unerased = match probe_completion_probs(
        endpoint,
        DIAG_PUBLIC_PROMPT,
        max_tokens,
        seed,
        n_probs,
        true,
        timeout,
    ) {
        Ok(d) => d,
        Err(e) => {
            let _ = session.erase_slot(0);
            return Err(e);
        }
    };
    let unerased_followup =
        compute_distribution_divergence(&dist_clean_1, &dist_unerased, DEFAULT_KL_EPS);
    let _ = session.erase_slot(0)?;

    let noise_valid = divergence_is_non_vacuous(&noise_floor)
        && noise_floor.mean_kl_nats <= MAX_GPU_NOISE_FLOOR_KL_NATS;
    let post_valid = divergence_is_non_vacuous(&post_confined);
    let sensitivity_valid = divergence_is_non_vacuous(&prefix_sensitivity);

    let kl_tol = (noise_floor.mean_kl_nats + 1e-9).max(1e-9);
    let inv09_isolated =
        conf.slot_erased && noise_valid && post_valid && post_confined.mean_kl_nats <= kl_tol;
    let pos_ctrl_detected = sensitivity_valid
        && (prefix_sensitivity.mean_kl_nats > 1e-4
            || prefix_sensitivity.max_abs_logprob_diff > 1e-3
            || !prefix_sensitivity.token_sequence_exact_match);

    let mut out = BTreeMap::new();
    out.insert(
        "passed".to_string(),
        JsonValue::Bool(inv09_isolated && pos_ctrl_detected),
    );
    out.insert(
        "confined_slot_erased".to_string(),
        JsonValue::Bool(conf.slot_erased),
    );
    out.insert(
        "confined_elapsed_ms".to_string(),
        JsonValue::Int(conf.elapsed_ms as i64),
    );
    out.insert("gpu_noise_floor".to_string(), noise_floor.to_json());
    out.insert(
        "gpu_noise_floor_bounded".to_string(),
        JsonValue::Bool(noise_valid),
    );
    out.insert(
        "post_confined_vs_clean".to_string(),
        post_confined.to_json(),
    );
    out.insert(
        "kl_sensitivity_prefix_control".to_string(),
        prefix_sensitivity.to_json(),
    );
    out.insert(
        "unerased_slot_followup".to_string(),
        unerased_followup.to_json(),
    );
    out.insert(
        "positive_control_detected".to_string(),
        JsonValue::Bool(pos_ctrl_detected),
    );
    Ok(JsonValue::Object(out))
}
