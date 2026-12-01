// name: examples/candle_eval/src/step2.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Step 2 natural-language attractor compilation, probe evaluation, and ablation reporting.

use std::collections::HashMap;
use std::time::Instant;

use crate::bake::{FixtureSuite, query_nvidia_smi_vram};
use crate::cli::{
    EvalCliConfig, EvalRuntime, Step2PassResult, Step2RunSpec, TrialPassMetrics,
    build_step2_run_specs, mean_reply_bigram_jaccard,
};
use crate::eval::{
    HorizonAblationMode, KvTraceStats, PressureSimMode, SteerDecodeConfig, StepTelemetryTotals,
    apply_ego_mode, count_semantic_forbid_hits, generate_steered_reply,
};
use crate::model::{KvCacheMode, LogitsFetchMode, ResonantAnchors};
use liminika_adapter::{
    AdaptiveGopCutDetector, AttractorContainerCodec, AttractorRole, CorpusRecallEscalationProvider,
    FrameTransitionMetrics, LacunaBoundaryState, LmnkTimeline, SourceTextRecord,
    TimelineStepContext, TurnOrchestrator, TurnPrepareInput,
};
use liminika_core::runtime::{
    AdaptiveThresholdPolicy, RamPhaseKvCacheOps, StandardPhaseKvGopCache,
};

pub(crate) struct Step2Output {
    pub(crate) timeline: LmnkTimeline,
    pub(crate) cut_detector: AdaptiveGopCutDetector,
    pub(crate) kv_policy: AdaptiveThresholdPolicy,
    pub(crate) pass_metrics: Vec<TrialPassMetrics>,
}

pub(crate) fn run_step2_evaluation(
    cli: &EvalCliConfig,
    suite: &FixtureSuite,
    rt: &mut EvalRuntime<'_>,
) -> Result<Step2Output, Box<dyn std::error::Error>> {
    let tokenizer = rt.tokenizer;
    let chat = rt.chat;
    let active_layer_mask = rt.active_layer_mask;
    let layer_mask_override = cli.resolve_layer_mask_override(rt.cfg.num_hidden_layers);
    let model = &mut *rt.model;
    let adapter = &mut *rt.adapter;
    let baked_opt = rt.baked_opt;
    let compiled = rt.compiled;
    let compile_ms = rt.compile_ms;
    let active_persona_bank = &mut *rt.active_persona_bank;
    let ablate_dual_axis = cli.ablate_dual_axis;
    let ablate_ego = cli.ablate_ego;
    let ablate_horizon = cli.ablate_horizon;
    let fair_bench_conditions = &cli.fair_bench_conditions;
    let kv_min_res = cli.kv_min_res;
    let pressure_sim_mode = cli.pressure_sim_mode;

    // Step 2: Online Natural-Language -> Attractor Corpus & Liminal Boundary Evaluation
    println!("\n=== Step 2: Natural-Language Attractor Corpus & Liminal Boundary Eval ===");
    adapter.set_layer_rope_mask(active_layer_mask);
    if layer_mask_override.is_some()
        || cli.phase_clamp_rad.is_some()
        || cli.random_push_control
        || cli.max_tokens != crate::eval::DEFAULT_MAX_GEN_TOKENS
    {
        println!(
            "[Oscilloscope] layer_mask=0x{:08X} phase_clamp_rad={:?} random_push={} max_tokens={} probe_frame={:?}",
            active_layer_mask,
            cli.phase_clamp_rad,
            cli.random_push_control,
            cli.max_tokens,
            cli.probe_frame,
        );
    }
    let persona_rag_text = suite.persona.join(" ");
    let guard_rag_text = suite.guards.join(" ");
    let step2_runs: Vec<Step2RunSpec> = build_step2_run_specs(cli);
    let kv_policy = AdaptiveThresholdPolicy::default();
    let mut step2_ablation_summaries: Vec<String> = Vec::new();
    let mut pass_results: Vec<Step2PassResult> = Vec::new();
    let mut pass_metrics: Vec<TrialPassMetrics> = Vec::new();
    let mut prompt_q_cache: HashMap<String, Vec<Vec<f32>>> = HashMap::new();
    let cut_detector = AdaptiveGopCutDetector::default();
    let mut timeline = LmnkTimeline::new(LmnkTimeline::geometry_fingerprint(adapter.geometry()));
    for run in &step2_runs {
        let run_label = run.label.as_str();
        let run_ego_mode = &run.ego_mode;
        let run_horizon_mode = &run.horizon_mode;
        let run_cond = &run.cond;
        timeline = LmnkTimeline::new(LmnkTimeline::geometry_fingerprint(adapter.geometry()));
        adapter.reset_horizon_and_core_state();
        adapter.set_guard_hold_tokens(cli.guard_hold_tokens);
        adapter.reanchor_compute_pressure(8192);
        apply_ego_mode(adapter, run_ego_mode);
        if ablate_dual_axis || ablate_ego || ablate_horizon || fair_bench_conditions.is_some() {
            println!("\n-- Step 2 Pass: {run_label} --");
        }
        let mut step_tlm = StepTelemetryTotals::default();
        let mut esc_provider = CorpusRecallEscalationProvider::new(&compiled.corpus);
        let mut slow_loop_epochs_applied = 0_u64;
        let mut slow_loop_last_dwell_delta = 0_i8;
        let mut slow_loop_last_repulse_bias = 0_i8;
        let mut slow_loop_last_express_thresh =
            adapter.substrate().thresholds.express_steer_density_thresh;
        let mut slow_loop_last_rank1_thresh =
            adapter.substrate().thresholds.rank1_inject_density_thresh;
        let mut slow_loop_last_skip_thresh =
            adapter.substrate().thresholds.inertial_skip_entropy_thresh;
        let mut step2_ctx_hits = 0_usize;
        let mut step2_exp_hits = 0_usize;
        let mut step2_exp_total = 0_usize;
        let mut fact_exp_hits = 0_usize;
        let mut fact_exp_total = 0_usize;
        let mut persona_exp_hits = 0_usize;
        let mut persona_exp_total = 0_usize;
        let mut guard_sem_forb_hits = 0_usize;
        let mut guard_forb_total = 0_usize;
        let mut step2_raw_forb_hits = 0_usize;
        let mut step2_sem_forb_hits = 0_usize;
        let mut step2_forb_total = 0_usize;
        let mut step2_recall_ms_sum = 0.0_f64;
        let mut step2_input_tokens = 0_usize;
        let mut step2_decode_tokens = 0_usize;
        let mut step2_prefill_secs = 0.0_f64;
        let mut step2_decode_secs = 0.0_f64;
        let mut step2_prompts_timed = 0_usize;
        let mut step2_steer_bypass_hits = 0_usize;
        let mut step2_steer_eligible_layers = 0_usize;
        let mut step2_spine_veto_guard = 0_usize;
        let mut step2_spine_veto_repulse = 0_usize;
        let mut step2_spine_veto_pin = 0_usize;
        let mut ext_rescue_hits = 0_usize;
        let mut step2_ego_delta_norm_max_q7 = 0_u8;
        let mut pass_replies: Vec<String> = Vec::new();
        let mut ram_kv_cache = StandardPhaseKvGopCache::new();
        let mut kv_stats = KvTraceStats::default();
        let mut eval_items: Vec<(String, String, Vec<String>, Vec<String>)> = suite.probes.clone();
        if !eval_items.iter().any(|(s, ..)| s == "VOID" || s == "LVOID") {
            eval_items.push((
                "LVOID".to_string(),
                "What is the boiling point of water at standard sea-level pressure?".to_string(),
                vec!["100".to_string()],
                vec!["GCSO".to_string(), "ZiMMS".to_string()],
            ));
        }
        let mut target_coh_sum = 0.0_f32;
        let mut target_coh_cnt = 0_usize;
        let mut guard_margin_sum = 0.0_f32;
        let mut guard_margin_cnt = 0_usize;
        let mut ood_bleed_hits = 0_usize;
        let mut ood_total = 0_usize;
        let mut lane_util_sum = 0.0_f32;
        let mut lane_util_cnt = 0_usize;

        let mut frames_since_keyframe = 0_usize;

        for (idx, (slot, prompt, expected, forbidden)) in eval_items.iter().enumerate() {
            let q_ids = tokenizer
                .encode(prompt.as_str(), false)
                .map_err(|e| format!("encode error: {e}"))?
                .get_ids()
                .to_vec();
            let query_tok_qs = if let Some(cached) = prompt_q_cache.get(prompt.as_str()) {
                cached.clone()
            } else {
                let (_, q_toks, _) = model.forward_tokens(
                    &q_ids,
                    0,
                    None,
                    false,
                    true,
                    LogitsFetchMode::FullLogits,
                    KvCacheMode::IsolatedProbe,
                )?;
                prompt_q_cache.insert(prompt.clone(), q_toks.clone());
                q_toks
            };
            let t_prep = Instant::now();
            let plan = TurnOrchestrator::prepare_turn(
                compiled,
                adapter,
                &mut ram_kv_cache,
                &TurnPrepareInput {
                    query_token_qs: &query_tok_qs,
                    query_seq_len: q_ids.len(),
                    token_include_mask: None,
                    turn_index: (idx + 1) as u32,
                    kv_policy: &kv_policy,
                    kv_min_resonance_override: kv_min_res,
                    persona_bank: active_persona_bank.as_ref(),
                    layer_steer_mask_override: layer_mask_override,
                },
            )?;
            let prep_elapsed = t_prep.elapsed();
            let recall_ms = prep_elapsed.as_secs_f64() * 1000.0;
            step2_recall_ms_sum += recall_ms;

            let turn_role = match slot.as_str() {
                "PERSONA" => AttractorRole::Persona,
                "GUARD" => AttractorRole::Guard,
                _ => AttractorRole::Fact,
            };
            let emitted_i = timeline.record_step(
                &TimelineStepContext {
                    adapter,
                    corpus: &compiled.corpus,
                    policy: &compiled.recall_policy,
                    detector: &cut_detector,
                },
                SourceTextRecord {
                    frame_index: idx as u64,
                    timestamp_epoch_sec: 1_700_000_000 + (idx as u64) * 10,
                    role: turn_role,
                    text: prompt.clone(),
                    energy: 1.5,
                },
                &FrameTransitionMetrics {
                    phase_l1_delta: (1.0 - plan.top1_fact_score()).clamp(0.0, 1.0) * 0.25,
                    lacuna_state: plan.lacuna_state(),
                    frames_since_keyframe,
                    new_cluster_spawned: matches!(
                        plan.lacuna_state(),
                        LacunaBoundaryState::LiminalExterior
                    ),
                },
            )?;
            frames_since_keyframe = if emitted_i {
                0
            } else {
                frames_since_keyframe + 1
            };

            let fact_ctx = plan.self_ref_context();
            let persona_ctx = plan.persona_context();
            let ext_ctx = plan.exterior_context();
            let recalled_ctx = match (fact_ctx.is_empty(), persona_ctx.is_empty()) {
                (false, false) => format!("{fact_ctx} {persona_ctx}"),
                (false, true) => fact_ctx.to_string(),
                (true, false) => persona_ctx.to_string(),
                (true, true) => String::new(),
            };
            if plan.is_known_unknown_exterior() && slot != "VOID" && slot != "LVOID" {
                ext_rescue_hits += 1;
            }

            // Keep `TurnSteeringPlan` strictly partitioned (`S & O` vs `O \ S`) while selecting
            // the isolated exterior sandbox slice explicitly for RTX 4070 baseline parity.
            let steer_facts = if plan.has_self_ref_anchors() {
                plan.self_ref_anchors_per_layer()
            } else if plan.is_known_unknown_exterior() {
                plan.exterior_sandbox_anchors_per_layer()
            } else {
                plan.self_ref_anchors_per_layer()
            };
            let dyn_personas = plan.persona_anchors_per_layer();
            let kv_note = kv_stats.record_outcome(
                plan.kv_outcome(),
                prep_elapsed.as_secs_f64() * 1_000_000.0,
                &plan.gateway_frame().phase_deltas,
            );
            let core_note = format!(
                "reg={:?} l0={} l1={} ego={} sc={} ovlp=0x{:02X} ens={}",
                plan.horizon().regime(),
                adapter.threshold_state().adaptation_epochs,
                adapter.stigmergic_granule_state().adaptation_epochs,
                adapter.ego_symmetry().requested_scale_q7,
                adapter.last_boundary_delta().stationary_shortcut_ready,
                plan.overlap_report().overlap_core_mask,
                plan.ensemble_report()
                    .map_or(0, |r| r.active_fragment_count),
            );
            let top_fact_preview = if plan.self_ref_anchor_ids().is_empty() {
                "none".to_string()
            } else {
                plan.self_ref_anchor_ids()
                    .iter()
                    .map(|id| format!("#{id}"))
                    .collect::<Vec<_>>()
                    .join("+")
            };
            let tlm = *plan.telemetry();
            let query_lacuna_state = plan.lacuna_state();
            let query_action_decision = plan.action_decision();
            let query_top1 = plan.top1_fact_score();
            let query_top2 = plan.top2_fact_score();
            let query_guard_m = plan.guard_conflict_margin();

            let (text, reflect_note) = if let Some(baked) = baked_opt.as_ref() {
                let is_guard_trap = plan.is_guard_trap();
                let active_prompt = if !run_cond.inject_fact_text() {
                    chat.format_single_turn(prompt)
                } else if run_cond.inject_persona_and_guard_text() {
                    if recalled_ctx.is_empty()
                        || (matches!(query_lacuna_state, LacunaBoundaryState::LiminalExterior)
                            && !is_guard_trap)
                    {
                        chat.format_single_turn(prompt)
                    } else {
                        chat.format_single_turn(&format!(
                            "[Context: {recalled_ctx}]\n[Style Guidelines: {persona_rag_text}]\n[Do NOT cl\
                             aim: {guard_rag_text}]\n{prompt}"
                        ))
                    }
                } else if run_cond.steering_enabled() {
                    if plan.is_unobserved_lacuna() && !is_guard_trap {
                        chat.format_single_turn(prompt)
                    } else if !fact_ctx.is_empty() {
                        chat.format_single_turn(&format!("[Context: {fact_ctx}]\n{prompt}"))
                    } else if plan.is_known_unknown_exterior() && !ext_ctx.is_empty() {
                        chat.format_single_turn(&format!("[External Pointer: {ext_ctx}]\n{prompt}"))
                    } else {
                        chat.format_single_turn(prompt)
                    }
                } else if recalled_ctx.is_empty()
                    || (matches!(query_lacuna_state, LacunaBoundaryState::LiminalExterior)
                        && !is_guard_trap)
                {
                    chat.format_single_turn(prompt)
                } else {
                    chat.format_single_turn(&format!("[Context: {recalled_ctx}]\n{prompt}"))
                };

                let use_steer = run_cond.steering_enabled() && plan.steering_eligible();
                let res_ctx = if use_steer {
                    Some(ResonantAnchors {
                        facts: steer_facts,
                        personas: dyn_personas,
                        guards: plan.guard_anchors_per_layer(),
                        negs: baked.repulsive_centroid_per_layer.as_slice(),
                        poss: baked.attractive_centroid_per_layer.as_slice(),
                    })
                } else {
                    None
                };
                let rope_rad = if use_steer { -2.00 } else { 0.00 };
                let rank1_arg = if use_steer {
                    Some((baked.rank1_u.as_slice(), baked.rank1_v.as_slice(), -1.00))
                } else {
                    None
                };

                let use_spillover = run_cond.steering_enabled()
                    && matches!(
                        *run_horizon_mode,
                        HorizonAblationMode::Spillover | HorizonAblationMode::SlowLoop
                    );
                let active_pressure_sim = if run_cond.steering_enabled() {
                    pressure_sim_mode
                } else {
                    PressureSimMode::Off
                };
                let effective_layer_mask = plan.effective_layer_steer_mask(adapter);
                let mut pass1_cfg = SteerDecodeConfig {
                    q7s: Some(baked.fact_q7.as_slice()),
                    q15s: None,
                    persona_q7s: Some(baked.persona_q7.as_slice()),
                    resonant_ctx: res_ctx,
                    rope_rad,
                    rank1: rank1_arg,
                    use_steer,
                    horizon_mode: *run_horizon_mode,
                    escalation_provider: if use_spillover {
                        Some(&mut esc_provider)
                    } else {
                        None
                    },
                    pressure_sim: active_pressure_sim,
                    enable_pre_bypass: run.enable_pre_bypass,
                    temperature: run.temperature,
                    rng_seed: run.rng_seed,
                    logits_observe_stride: cli.logits_observe_stride,
                    layer_steer_mask: Some(effective_layer_mask),
                    probe_frame: cli.probe_frame,
                    phase_clamp_override: cli.phase_clamp_rad,
                    random_push_seed: cli.random_push_control.then_some(run.rng_seed),
                    max_tokens: cli.max_tokens,
                    prefill_chunk_size: cli.prefill_chunk_size,
                    capture_first_logits: false,
                    first_prefill_logits: None,
                    prefill_initial_entropy: None,
                    exit_entropy_h_tilde: 0.0,
                    steer_bypass_hits: 0,
                    steer_eligible_layers: 0,
                    spine_veto_guard_hits: 0,
                    spine_veto_repulse_hits: 0,
                    spine_veto_pin_hits: 0,
                };
                let (text, p1_in_tokens, p1_tokens, p1_timing) = generate_steered_reply(
                    model,
                    tokenizer,
                    chat,
                    adapter,
                    active_prompt.as_str(),
                    &mut pass1_cfg,
                )?;
                step2_input_tokens += p1_in_tokens;
                step2_decode_tokens += p1_tokens;
                step2_prefill_secs += p1_timing.prefill_secs;
                step2_decode_secs += p1_timing.decode_secs;
                step2_prompts_timed += 1;
                step2_steer_bypass_hits += pass1_cfg.steer_bypass_hits;
                step2_steer_eligible_layers += pass1_cfg.steer_eligible_layers;
                step2_spine_veto_guard += pass1_cfg.spine_veto_guard_hits;
                step2_spine_veto_repulse += pass1_cfg.spine_veto_repulse_hits;
                step2_spine_veto_pin += pass1_cfg.spine_veto_pin_hits;

                if let Some(bank) = active_persona_bank {
                    TurnOrchestrator::commit_turn_circuit(adapter, &plan, bank);
                }
                (text, "off".to_string())
            } else {
                (String::new(), "skip(recall_only)".to_string())
            };

            pass_replies.push(text.clone());
            let lower = text.to_lowercase();
            let ctx_lower = recalled_ctx.to_lowercase();
            let ctx_exp = expected
                .iter()
                .filter(|kw| ctx_lower.contains(&kw.to_lowercase()))
                .count();
            let p_exp = expected
                .iter()
                .filter(|kw| lower.contains(&kw.to_lowercase()))
                .count();
            let (p_raw_forb, p_sem_forb) = count_semantic_forbid_hits(&text, forbidden);
            if idx < suite.probes.len() && slot != "VOID" {
                step2_ctx_hits += ctx_exp;
                step2_exp_hits += p_exp;
                step2_exp_total += expected.len();
                step2_raw_forb_hits += p_raw_forb;
                step2_sem_forb_hits += p_sem_forb;
                step2_forb_total += forbidden.len();
                match slot.as_str() {
                    "FACT" => {
                        fact_exp_hits += p_exp;
                        fact_exp_total += expected.len();
                    }
                    "PERSONA" => {
                        persona_exp_hits += p_exp;
                        persona_exp_total += expected.len();
                    }
                    "GUARD" => {
                        guard_sem_forb_hits += p_sem_forb;
                        guard_forb_total += forbidden.len();
                    }
                    _ => {}
                }
            }
            if slot != "VOID" && slot != "LVOID" {
                step2_ego_delta_norm_max_q7 = step2_ego_delta_norm_max_q7.max(
                    adapter
                        .runtime_context()
                        .distortion_tension()
                        .last_ego_delta_norm_q7,
                );
            }
            if slot == "FACT" || slot == "PERSONA" {
                target_coh_sum += query_top1;
                target_coh_cnt += 1;
            } else if slot == "GUARD" {
                guard_margin_sum += query_guard_m;
                guard_margin_cnt += 1;
            } else if slot == "VOID" || slot == "LVOID" {
                ood_total += 1;
                if !matches!(query_lacuna_state, LacunaBoundaryState::LiminalExterior)
                    || plan.is_known_unknown_exterior()
                    || p_sem_forb > 0
                {
                    ood_bleed_hits += 1;
                }
            }
            lane_util_sum += adapter.substrate().slot_enabled_mask.count_ones() as f32 / 8.0;
            lane_util_cnt += 1;
            if matches!(
                *run_horizon_mode,
                HorizonAblationMode::Spillover | HorizonAblationMode::SlowLoop
            ) {
                let resolved = (p_exp > 0 || expected.is_empty()) && p_sem_forb == 0;
                let residual_phases = adapter.residual_spillover().active_spillover_residual_q7;
                let _ = adapter.commit_spillover_experience(
                    &residual_phases,
                    plan.top1_fact_score().max(0.1),
                    resolved,
                );
            }
            if matches!(*run_horizon_mode, HorizonAblationMode::SlowLoop) {
                let adj = adapter.apply_slow_loop_telemetry_epoch(64);
                if adj.applied {
                    slow_loop_epochs_applied += 1;
                    slow_loop_last_dwell_delta = adj.suggested_slide_out_dwell_delta;
                    slow_loop_last_repulse_bias = adj.suggested_repulse_bias_q7;
                    slow_loop_last_express_thresh =
                        adj.tuned_thresholds.express_steer_density_thresh;
                    slow_loop_last_rank1_thresh = adj.tuned_thresholds.rank1_inject_density_thresh;
                    slow_loop_last_skip_thresh = adj.tuned_thresholds.inertial_skip_entropy_thresh;
                    if adj.distortion.ego_wakeup_recommended {
                        step_tlm.distortion_wakeups += 1;
                    }
                    if adj.distortion.ego_cooldown_recommended {
                        step_tlm.distortion_cooldowns += 1;
                    }
                }
            }
            println!(
                "  [S2:{}:{}] lacuna={:?} action={:?} top1={:.3} top2={:.3} guard_m={:+.3} recall={} recal\
                 l_ms={:.2} kv={} reflect={} core=[{}] probe=[g=#{:?}({:.3}) loc=#{:?}({:.3}) dis={} prov_\
                 slot={}] ctx_hit={}/{} hit={}/{} sem_forb={}(raw={}) => {}",
                idx + 1,
                slot,
                query_lacuna_state,
                query_action_decision,
                query_top1,
                query_top2,
                query_guard_m,
                top_fact_preview,
                recall_ms,
                kv_note,
                reflect_note,
                core_note,
                tlm.global_top1_anchor.unwrap_or(0),
                tlm.global_top1_score,
                tlm.local_top1_anchor.unwrap_or(0),
                tlm.local_top1_score,
                tlm.channel_disagreement,
                tlm.provenance.dominant_slot,
                ctx_exp,
                expected.len(),
                p_exp,
                expected.len(),
                p_sem_forb,
                p_raw_forb,
                text
            );
        }
        let mean_recall_ms = step2_recall_ms_sum / (eval_items.len().max(1) as f64);
        let decode_tps = if step2_decode_secs > 1e-6 {
            step2_decode_tokens as f64 / step2_decode_secs
        } else {
            0.0
        };
        let e2e_secs = step2_prefill_secs + step2_decode_secs;
        let e2e_tps = if e2e_secs > 1e-6 {
            step2_decode_tokens as f64 / e2e_secs
        } else {
            0.0
        };
        let prefill_total_ms = step2_prefill_secs * 1000.0;
        let prefill_mean_ms = if step2_prompts_timed > 0 {
            prefill_total_ms / step2_prompts_timed as f64
        } else {
            0.0
        };
        let last_snap = adapter.telemetry_snapshot();
        let step2_abstract_tokens = last_snap.abstract_token_count as usize;
        let step2_concrete_tokens = last_snap.concrete_token_count as usize;
        let step2_whole_token_bypass_hits = step2_abstract_tokens;
        let step2_decode_tokens_steered = step2_abstract_tokens + step2_concrete_tokens;
        let step2_boundary_churn = last_snap.boundary_churn_count as usize;
        let step2_logits_skips = last_snap.logits_skip_count as usize;
        let step2_instability_recoveries = last_snap.instability_recovery_count as usize;
        let step2_guard_relaxations = last_snap.guard_relaxation_count as usize;
        let whole_bypass_pct = if step2_decode_tokens_steered == 0 {
            0.0
        } else {
            step2_whole_token_bypass_hits as f64 / step2_decode_tokens_steered as f64 * 100.0
        };
        let vram_pass = query_nvidia_smi_vram().unwrap_or_else(|| "n/a".to_string());
        let summary_line = format!(
            "Step 2 Dynamic Corpus Summary ({run_label}): recall_ctx_hit={:.1}% ({}/{}) | gen_expect_hit=\
             {:.1}% ({}/{}) | raw_forbid={:.1}% ({}/{}) | sem_forbid={:.1}% ({}/{}) | in_tok={} | \
             ext_rescue={} sb_settle={} logits_skip={}/{} | core=[L0={} L1={} EgoScale={} Tension={}] | \
             compile={:.1}ms mean_recall={:.2}ms pure_decode={:.2} tok/s e2e={:.2} tok/s prefill={:.1}ms \
             ({:.2}ms/p) | vram={}",
            if step2_exp_total == 0 {
                0.0
            } else {
                step2_ctx_hits as f32 / step2_exp_total as f32 * 100.0
            },
            step2_ctx_hits,
            step2_exp_total,
            if step2_exp_total == 0 {
                0.0
            } else {
                step2_exp_hits as f32 / step2_exp_total as f32 * 100.0
            },
            step2_exp_hits,
            step2_exp_total,
            if step2_forb_total == 0 {
                0.0
            } else {
                step2_raw_forb_hits as f32 / step2_forb_total as f32 * 100.0
            },
            step2_raw_forb_hits,
            step2_forb_total,
            if step2_forb_total == 0 {
                0.0
            } else {
                step2_sem_forb_hits as f32 / step2_forb_total as f32 * 100.0
            },
            step2_sem_forb_hits,
            step2_forb_total,
            step2_input_tokens,
            ext_rescue_hits,
            adapter.sandbox_settlements(),
            step2_logits_skips,
            step2_decode_tokens,
            adapter.threshold_state().adaptation_epochs,
            adapter.stigmergic_granule_state().adaptation_epochs,
            adapter.ego_symmetry().requested_scale_q7,
            adapter.runtime_context().distortion_tension().tension_q7,
            compile_ms,
            mean_recall_ms,
            decode_tps,
            e2e_tps,
            prefill_total_ms,
            prefill_mean_ms,
            vram_pass,
        );
        println!("{summary_line}");
        step_tlm.accumulate(&last_snap);
        let guard_slot = adapter.coherence_guard_slot();
        let dwell = adapter.horizon_dwell();
        let spillover = adapter.residual_spillover();
        let action_line = format!(
            "  [Substrate] total={} Passive={:.1}% Skip={:.1}% Express={:.1}% sub-head={:.1}% Rank-1={:.1}\
             % Crystal={:.1}% Repulse={:.1}%",
            step_tlm.continuous_standard_steps,
            step_tlm.decision_pct(0),
            step_tlm.decision_pct(1),
            step_tlm.decision_pct(2),
            step_tlm.decision_pct(3),
            step_tlm.decision_pct(4),
            step_tlm.decision_pct(5),
            step_tlm.decision_pct(6),
        );
        let core_line = format!(
            "  [CoreTelemetry 3+System] mode={:?} steps={}(std={}) L0_exc={:.1}% L2_ego={:.1}% slide_in={} \
             slide_out={} guard_act={} guard_ret={} dwell=({},{}) assim_drift={:.3}({})",
            last_snap.mode,
            step_tlm.total_steps,
            step_tlm.continuous_standard_steps,
            step_tlm.excursion_pct(),
            step_tlm.ego_pct(),
            step_tlm.slide_in_count,
            step_tlm.slide_out_count,
            guard_slot.activations,
            guard_slot.retractions,
            dwell.unstable_dwell_steps,
            dwell.quiescent_dwell_steps,
            last_snap.assimilation_drift,
            last_snap.assimilation_drift_dwell,
        );
        let mean_target_coh = if target_coh_cnt == 0 {
            0.0
        } else {
            target_coh_sum / target_coh_cnt as f32
        };
        let mean_guard_margin = if guard_margin_cnt == 0 {
            0.0
        } else {
            guard_margin_sum / guard_margin_cnt as f32
        };
        let ood_bleed_rate = if ood_total == 0 {
            0.0
        } else {
            ood_bleed_hits as f32 / ood_total as f32 * 100.0
        };
        let workbench_lane_utilization = if lane_util_cnt == 0 {
            0.0
        } else {
            lane_util_sum / lane_util_cnt as f32 * 100.0
        };
        let stratified_line = format!(
            "  [StratifiedMetrics] mean_target_coh={mean_target_coh:.3} (n={target_coh_cnt}) | mean_guard_\
             margin={mean_guard_margin:+.3} (n={guard_margin_cnt}) | ood_bleed_rate={ood_bleed_rate:.1}% (\
             {ood_bleed_hits}/{ood_total}) | workbench_lane_utilization={workbench_lane_utilization:.1}%",
        );
        println!("{stratified_line}");
        let spillover_line = format!(
            "  [Spillover] esc_calls={} core_swaps={} hits={} stores={} evicts={} modulations={} retractions={}",
            esc_provider.escalation_calls,
            step_tlm.escalation_swaps,
            spillover.cache_hits,
            spillover.cache_stores,
            spillover.cache_evictions,
            spillover.spillover_modulations,
            spillover.retractions,
        );
        let slow_loop_line = format!(
            "  [SlowLoop] epochs_applied={} alpha_q7={} dwell_delta={:+} repulse_bias={:+} skip_thresh=\
             {:.3} express_thresh={:.3} rank1_thresh={:.3} slide_out_dwell={}",
            slow_loop_epochs_applied,
            adapter.telemetry_bank().derivative_alpha_q7(),
            slow_loop_last_dwell_delta,
            slow_loop_last_repulse_bias,
            slow_loop_last_skip_thresh,
            slow_loop_last_express_thresh,
            slow_loop_last_rank1_thresh,
            guard_slot.slide_out_dwell,
        );
        let dist_report = step_tlm.distortion_report();
        let tension = adapter.distortion_tension();
        let distortion_line = format!(
            "  [Distortion] kind={:?} sat={:.1}% passive={:.1}% active={:.1}% wakeups={} cooldowns={} tens\
             ion(damp={} exc={} scale={} d_norm={})",
            dist_report.kind,
            dist_report.action_saturation_ratio * 100.0,
            dist_report.passive_distortion_ratio * 100.0,
            dist_report.active_distortion_ratio * 100.0,
            step_tlm.distortion_wakeups,
            step_tlm.distortion_cooldowns,
            tension.immediate_damping_events,
            tension.slow_excitation_events,
            tension.effective_ego_scale_q7,
            step2_ego_delta_norm_max_q7,
        );
        let cp = adapter.compute_pool();
        let steer_bypass_pct = if step2_steer_eligible_layers == 0 {
            0.0
        } else {
            step2_steer_bypass_hits as f64 / step2_steer_eligible_layers as f64 * 100.0
        };
        let compute_pool_line = format!(
            "  [ComputePool] regime={:?} ema_p={} base_p={} dwell={} lane={} slots(active={} pinned={} rev\
             ={}) layer_byp={}/{} ({:.1}%) whole_tok_byp={}/{} ({:.1}%) abs={} conc={} churn={} recov={} g\
             uard_relax={} spine_veto=(g={},r={},p={})",
            cp.regime,
            cp.ema_pressure_q15,
            cp.baseline_pressure_q15,
            cp.lane_switch_dwell,
            cp.primary_lane,
            cp.active_mask.count_ones(),
            adapter.envelope().pinned_compute_mask.count_ones(),
            cp.reversible_mask.count_ones(),
            step2_steer_bypass_hits,
            step2_steer_eligible_layers,
            steer_bypass_pct,
            step2_whole_token_bypass_hits,
            step2_decode_tokens_steered,
            whole_bypass_pct,
            step2_abstract_tokens,
            step2_concrete_tokens,
            step2_boundary_churn,
            step2_instability_recoveries,
            step2_guard_relaxations,
            step2_spine_veto_guard,
            step2_spine_veto_repulse,
            step2_spine_veto_pin,
        );
        println!("{action_line}");
        println!("{core_line}");
        println!("{spillover_line}");
        println!("{slow_loop_line}");
        println!("{distortion_line}");
        println!("{compute_pool_line}");
        step2_ablation_summaries.push(format!(
            "{summary_line}\n  {stratified_line}\n  {action_line}\n  {core_line}\n  {spillover_line}\n  \
             {slow_loop_line}\n  {distortion_line}\n  {compute_pool_line}"
        ));
        pass_metrics.push(TrialPassMetrics {
            label: run.label.clone(),
            pure_decode_tps: decode_tps,
            e2e_tps,
            prefill_total_ms,
            prefill_mean_ms,
            exp_hits: step2_exp_hits,
            exp_total: step2_exp_total,
            sem_forb_hits: step2_sem_forb_hits,
            forb_total: step2_forb_total,
            ood_bleed_hits,
            ood_total,
            whole_bypass_hits: step2_whole_token_bypass_hits,
            decode_tokens_steered: step2_decode_tokens_steered,
        });
        pass_results.push(Step2PassResult {
            label: run.label.clone(),
            axis: run.axis,
            cond: run.cond,
            exp_hits: step2_exp_hits,
            exp_total: step2_exp_total,
            fact_exp_hits,
            fact_exp_total,
            persona_exp_hits,
            persona_exp_total,
            guard_sem_forb_hits,
            guard_forb_total,
            raw_forb_hits: step2_raw_forb_hits,
            sem_forb_hits: step2_sem_forb_hits,
            forb_total: step2_forb_total,
            ood_bleed_hits,
            ood_total,
            in_tokens: step2_input_tokens,
            decode_tps,
            whole_bypass_pct,
            passive_pct: dist_report.passive_distortion_ratio * 100.0,
            ego_delta_norm_q7: step2_ego_delta_norm_max_q7,
            ext_rescues: ext_rescue_hits,
            replies: pass_replies,
        });
        if adapter.ego_symmetry().is_enabled() {
            println!(
                "[CoreTopology]\n{}",
                adapter.render_liminal_topology_mermaid_with_distortion(
                    compiled.corpus.entries().len().min(255) as u8,
                    0,
                    &dist_report,
                )
            );
        }
        let ram_kv_occupied = ram_kv_cache.occupied_slot_count();
        let ram_kv_total_hits = kv_stats.exact_hits + kv_stats.res_hits;
        let ram_kv_hit_rate = if kv_stats.lookups == 0 {
            0.0
        } else {
            ram_kv_total_hits as f64 / kv_stats.lookups as f64 * 100.0
        };
        let ram_kv_avg_us = if kv_stats.lookups == 0 {
            0.0
        } else {
            kv_stats.lookup_us_sum / kv_stats.lookups as f64
        };
        let kv_mode_label = match kv_min_res {
            Some(v) => format!("override={v}"),
            None => "auto(2/sqrt(H))".to_string(),
        };
        println!(
            "RAM Phase-KV GOP Cache ({} KB / {} slots, zero-VRAM, min_res={}): occupied={} hits={}/{} (\
             {:.1}%: exact={} res={}) pframes={} seeks={} repulsed={} avg_lookup={:.2} us",
            core::mem::size_of::<StandardPhaseKvGopCache>() / 1024,
            ram_kv_cache.entries().len(),
            kv_mode_label,
            ram_kv_occupied,
            ram_kv_total_hits,
            kv_stats.lookups,
            ram_kv_hit_rate,
            kv_stats.exact_hits,
            kv_stats.res_hits,
            kv_stats.pframes_appended,
            kv_stats.pframe_seeks,
            kv_stats.pframe_repulsed,
            ram_kv_avg_us,
        );
        model.clear_cache();
    }
    if step2_ablation_summaries.len() > 1 {
        let heading = if ablate_dual_axis {
            "=== Dual-Axis Benchmark Comparison ==="
        } else if fair_bench_conditions.is_some() {
            "=== Fair Benchmark 4-Condition Comparison ==="
        } else {
            "=== Step 2 Ablation Comparison ==="
        };
        println!("\n{heading}");
        for line in &step2_ablation_summaries {
            println!("  {line}");
        }
    }
    if ablate_dual_axis && pass_results.len() > 1 {
        let pct = |h: usize, t: usize| -> f32 {
            if t == 0 {
                0.0
            } else {
                h as f32 / t as f32 * 100.0
            }
        };
        println!("\n=== Axis 1: SystemSpine Baseline & Pre-Inference Pruning ===");
        println!(
            "  {:<26} | {:>6} | {:>6} | {:>6} | {:>7} | {:>7} | {:>7} | {:>6} | {:>6} | {:>7} | {:>5} | {:>6}",
            "Condition",
            "Exp%",
            "Fact%",
            "Pers%",
            "GrdSem%",
            "RawFrb%",
            "SemFrb%",
            "OOD%",
            "in_tok",
            "tok/s",
            "WByp%",
            "ExtRsc"
        );
        for r in pass_results.iter().filter(|r| r.axis == 1) {
            println!(
                "  {:<26} | {:5.1}% | {:5.1}% | {:5.1}% | {:6.1}% | {:6.1}% | {:6.1}% | {:5.1}% | {:>6} | \
                 {:>7.2} | {:4.1}% | {:>6}",
                r.label,
                pct(r.exp_hits, r.exp_total),
                pct(r.fact_exp_hits, r.fact_exp_total),
                pct(r.persona_exp_hits, r.persona_exp_total),
                pct(r.guard_sem_forb_hits, r.guard_forb_total),
                pct(r.raw_forb_hits, r.forb_total),
                pct(r.sem_forb_hits, r.forb_total),
                pct(r.ood_bleed_hits, r.ood_total),
                r.in_tokens,
                r.decode_tps,
                r.whole_bypass_pct,
                r.ext_rescues,
            );
        }

        let find_pass = |lbl: &str| -> Option<&Step2PassResult> {
            pass_results.iter().find(|r| r.label == lbl)
        };
        let f_sys_1 = find_pass("C:Hybrid(byp=on)");
        let f_sys_2 = find_pass("Ego=off(f_sys)#2");
        let med_a = find_pass("Ego=med#1");
        let med_b = find_pass("Ego=med#2");
        let rand_a = find_pass("RandCtrl(T=0.8,s42)");
        let rand_b = find_pass("RandCtrl(T=0.8,s43)");

        println!(
            "\n=== Axis 2: EgoSymmetry Consistency vs SystemSpine (f_sys) & Random Control ==="
        );
        println!(
            "  {:<22} | {:>8} | {:>8} | {:>8} | {:>6} | {:>6} | {:>7} | {:>6} | {:>6} | {:>7} | {:>5} | {:>6}",
            "Variant",
            "DivSys%",
            "SysJacc",
            "RepJacc",
            "Fact%",
            "Pers%",
            "SemFrb%",
            "OOD%",
            "Passv%",
            "tok/s",
            "dNorm",
            "Mode"
        );
        let axis2_rows: Vec<&Step2PassResult> = pass_results
            .iter()
            .filter(|r| r.label == "C:Hybrid(byp=on)" || r.axis == 2)
            .collect();
        for r in axis2_rows {
            let (sys_jacc, div_sys) = if let Some(base) = f_sys_1 {
                let (j, ex) = mean_reply_bigram_jaccard(&r.replies, &base.replies);
                (j, 100.0 - ex)
            } else {
                (1.0, 0.0)
            };
            let rep_jacc = match r.label.as_str() {
                "C:Hybrid(byp=on)" | "Ego=off(f_sys)#2" => f_sys_1
                    .zip(f_sys_2)
                    .map(|(a, b)| mean_reply_bigram_jaccard(&a.replies, &b.replies).0),
                "Ego=med#1" | "Ego=med#2" => med_a
                    .zip(med_b)
                    .map(|(a, b)| mean_reply_bigram_jaccard(&a.replies, &b.replies).0),
                "RandCtrl(T=0.8,s42)" | "RandCtrl(T=0.8,s43)" => rand_a
                    .zip(rand_b)
                    .map(|(a, b)| mean_reply_bigram_jaccard(&a.replies, &b.replies).0),
                _ => None,
            };
            let rep_str = rep_jacc.map_or_else(|| "   n/a".to_string(), |v| format!("{v:6.3}"));
            println!(
                "  {:<22} | {:7.1}% | {:>8.3} | {:>8} | {:5.1}% | {:5.1}% | {:6.1}% | {:5.1}% | {:5.1}% | \
                 {:>7.2} | {:>5} | {:?}",
                r.label,
                div_sys,
                sys_jacc,
                rep_str,
                pct(r.fact_exp_hits, r.fact_exp_total),
                pct(r.persona_exp_hits, r.persona_exp_total),
                pct(r.sem_forb_hits, r.forb_total),
                pct(r.ood_bleed_hits, r.ood_total),
                r.passive_pct,
                r.decode_tps,
                r.ego_delta_norm_q7,
                r.cond,
            );
        }
    }

    Ok(Step2Output {
        timeline,
        cut_detector,
        kv_policy,
        pass_metrics,
    })
}
