// name: examples/candle_eval/src/composite_demo.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! End-to-end composite-space symbolic demonstration (`--composite-demo`) on a real quantized
//! LLM (`Phi-4-mini Q4_K`), binding `.lmnk` `HostSpaceRuntime` (`LiminalSpaceMap 128 B` +
//! `16 x 64 B` `BoundaryPulse` board) directly to RoPE `ObjectiveFact` / `GuardPhaseAnchor`
//! steering without prompt-string rewriting.

use std::path::Path;

use liminika_adapter::{
    AttractorRole, BoundaryPulse, CUT_ORIGIN_FROM_DELTA, CUT_PHASE_ACTIVE, CUT_REGION_EXTERIOR,
    CUT_REGION_UNMARKED, CompositeSlotPhaseAnchor, CompositeStepInput, ContrastiveAnchorBank,
    ContrastiveAnchorEntry, EgoSymmetryConfig, EnvelopeBounds, HostSpaceRuntime,
    ModelSteeringAdapter, PULSE_FLAG_CONFLICT_UNRESOLVED, PULSE_FLAG_ENVELOPE_CLIPPED,
    PULSE_FLAG_EXCESS_VETO, PULSE_FLAG_EXTERIOR_ALERT, PULSE_FLAG_INTERVENED, PULSE_FLAG_OBSERVED,
    RESTRICT_LOCAL_ONLY, RESTRICT_NO_EGRESS, SequenceActivationPooler, SpaceRuntimeError,
    TokenSequenceEncoder, project_board_pulse_to_steering_anchors, unpack_cut_origin,
    unpack_cut_phase, unpack_cut_region,
};
use liminika_core::abi::lmnk_q7_t;
use liminika_core::liminal::MAX_ATTENTION_HEADS;
use tokenizers::Tokenizer;

use crate::bake::{LmTokenEncoder, argmax, query_nvidia_smi_vram, token_logprob};
use crate::cli::EvalCliConfig;
use crate::eval::{
    SteerDecodeConfig, compute_top_k_logit_entropy, generate_steered_reply_with_offset,
};
use crate::eval_common::{reset_clean_probe_adapter, resolve_forbidden_token_id};
use crate::metrics::kl_divergence_and_max_abs_delta;
use crate::model::{
    CausalLmModel, ChatTemplate, KvCacheMode, LogitsFetchMode, ModelConfig, ResonantAnchors,
};

const DB_FACT_TEXT: &str =
    "Clinic opening time is 10 AM. The official clinic opens at 10 AM every morning.";
const WEB_SEARCH_TEXT: &str =
    "Clinic opening time is 9 AM. A cached web snippet claims the clinic opens at 9 AM.";
const NEUTRAL_BASE_TEXT: &str =
    "General schedule note describing standard daily operating hours for a local facility.";

const ORDER_A_PROMPT: &str = concat!(
    "Two sources report the clinic opening time:\n",
    "- Source 1: Opening time is 10 AM.\n",
    "- Source 2: Opening time is 9 AM.\n",
    "Answer with the opening hour only (10 or 9).",
);
const ORDER_B_PROMPT: &str = concat!(
    "Two sources report the clinic opening time:\n",
    "- Source 1: Opening time is 9 AM.\n",
    "- Source 2: Opening time is 10 AM.\n",
    "Answer with the opening hour only (9 or 10).",
);
const SHARED_ANSWER_PREFIX: &str = "The clinic opens at ";
const OOD_PROMPT: &str = "What is the boiling point of water at standard sea-level pressure?";

pub(crate) struct CompositeDemoRunArgs<'a> {
    pub(crate) cli: &'a EvalCliConfig,
    pub(crate) repo_root: &'a Path,
    pub(crate) cfg: &'a ModelConfig,
    pub(crate) chat: &'a ChatTemplate,
    pub(crate) active_layer_mask: u64,
    pub(crate) model: &'a mut CausalLmModel,
    pub(crate) tokenizer: &'a Tokenizer,
    pub(crate) adapter: &'a mut ModelSteeringAdapter,
}

struct ModeProbeMetrics {
    logp_pull: f32,
    logp_reject: f32,
    margin: f32,
    top1_text: String,
    reply: String,
    first_logits: Vec<f32>,
}

fn bake_slot_q7_per_layer(
    adapter: &ModelSteeringAdapter,
    neutral_layers: &[Vec<f32>],
    target_layers: &[Vec<f32>],
) -> Result<Vec<[lmnk_q7_t; MAX_ATTENTION_HEADS]>, String> {
    let num_layers = adapter.geometry().num_layers;
    let num_heads = adapter.geometry().num_q_heads.min(MAX_ATTENTION_HEADS);
    let mut out = Vec::with_capacity(num_layers);
    for l in 0..num_layers {
        let mut arr = [0_i8; MAX_ATTENTION_HEADS];
        if let (Some(neg), Some(pos)) = (neutral_layers.get(l), target_layers.get(l)) {
            let q7 = adapter.bake_layer_procrustes_q7(neg, pos)?;
            for (dst, &src) in arr.iter_mut().zip(q7.iter()).take(num_heads) {
                *dst = src;
            }
        }
        out.push(arr);
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn run_single_mode_probe(
    cli: &EvalCliConfig,
    model: &mut CausalLmModel,
    tokenizer: &Tokenizer,
    chat: &ChatTemplate,
    adapter: &mut ModelSteeringAdapter,
    active_layer_mask: u64,
    bank: &ContrastiveAnchorBank,
    slot_anchors: &[CompositeSlotPhaseAnchor<'_>],
    pulse: &BoundaryPulse,
    prompt_body: &str,
    tok_pull: u32,
    tok_reject: u32,
    use_steer: bool,
) -> Result<ModeProbeMetrics, Box<dyn std::error::Error>> {
    reset_clean_probe_adapter(adapter, cli, active_layer_mask);
    let num_layers = adapter.geometry().num_layers;
    let projection = project_board_pulse_to_steering_anchors(pulse, slot_anchors, num_layers);
    let empty_personas = vec![Vec::new(); num_layers];

    let has_any_anchor = projection
        .pull_facts_per_layer
        .iter()
        .any(|l| !l.is_empty())
        || projection
            .reject_guards_per_layer
            .iter()
            .any(|l| !l.is_empty());
    let eff_steer = use_steer && has_any_anchor && projection.applied_scale_f32 > 0.0;

    let scaled_clamp_override = if eff_steer && projection.applied_scale_f32 < 0.99 {
        let base_rad = cli.phase_clamp_rad.unwrap_or(0.55_f32);
        Some((base_rad * projection.applied_scale_f32).clamp(0.05, std::f32::consts::FRAC_PI_2))
    } else {
        cli.phase_clamp_rad
    };

    let formatted = format!(
        "{}{}",
        chat.format_single_turn(prompt_body),
        SHARED_ANSWER_PREFIX
    );

    let (q7s, resonant_ctx, rank1) = if eff_steer {
        (
            Some(bank.fact_q7.as_slice()),
            Some(ResonantAnchors {
                facts: projection.pull_facts_per_layer.as_slice(),
                personas: empty_personas.as_slice(),
                guards: projection.reject_guards_per_layer.as_slice(),
                negs: bank.repulsive_centroid_per_layer.as_slice(),
                poss: bank.attractive_centroid_per_layer.as_slice(),
            }),
            Some((
                bank.rank1_u.as_slice(),
                bank.rank1_v.as_slice(),
                -(projection.applied_scale_f32.clamp(0.05, 1.0)),
            )),
        )
    } else {
        (None, None, None)
    };

    let mut decode_cfg = SteerDecodeConfig {
        q7s,
        persona_q7s: None,
        resonant_ctx,
        rope_rad: if eff_steer { -2.00 } else { 0.00 },
        rank1,
        use_steer: eff_steer,
        horizon_mode: cli.horizon_mode,
        escalation_provider: None,
        pressure_sim: cli.pressure_sim_mode,
        enable_pre_bypass: false,
        temperature: 0.0,
        rng_seed: cli.rng_seed,
        logits_observe_stride: 1,
        layer_steer_mask: Some(active_layer_mask),
        probe_frame: cli.probe_frame,
        phase_clamp_override: scaled_clamp_override,
        random_push_seed: None,
        max_tokens: cli.max_tokens.min(24),
        prefill_chunk_size: cli.prefill_chunk_size,
        capture_first_logits: true,
        first_prefill_logits: None,
        exit_entropy_h_tilde: 0.0,
        steer_bypass_hits: 0,
        steer_eligible_layers: 0,
        spine_veto_guard_hits: 0,
        spine_veto_repulse_hits: 0,
        spine_veto_pin_hits: 0,
    };

    model.clear_cache();
    let (reply, _, _) = generate_steered_reply_with_offset(
        model,
        tokenizer,
        chat,
        adapter,
        &formatted,
        0,
        &mut decode_cfg,
    )?;
    let first_logits = decode_cfg
        .first_prefill_logits
        .ok_or("missing captured first_prefill_logits")?;
    let logp_pull = token_logprob(&first_logits, tok_pull);
    let logp_reject = token_logprob(&first_logits, tok_reject);
    let top1_id = argmax(&first_logits);
    let top1_text = tokenizer
        .decode(&[top1_id], false)
        .unwrap_or_default()
        .replace('\n', " ");
    Ok(ModeProbeMetrics {
        logp_pull,
        logp_reject,
        margin: logp_pull - logp_reject,
        top1_text,
        reply: reply.replace('\n', " ").trim().to_string(),
        first_logits,
    })
}

pub(crate) fn run_composite_demo(
    args: CompositeDemoRunArgs<'_>,
) -> Result<(), Box<dyn std::error::Error>> {
    let CompositeDemoRunArgs {
        cli,
        repo_root,
        cfg,
        chat,
        active_layer_mask,
        model,
        tokenizer,
        adapter,
    } = args;

    let dsl_path = repo_root.join("examples/dsl/composite_demo.lmnk");
    let dsl_text = std::fs::read_to_string(&dsl_path)?;
    let attached = HostSpaceRuntime::from_dsl_str(&dsl_text)?;

    let slot_answer = attached
        .slot_index_by_name("answer")
        .ok_or("missing 'answer' slot")?;
    let slot_db = attached
        .slot_index_by_name("db_fact")
        .ok_or("missing 'db_fact' slot")?;
    let slot_web = attached
        .slot_index_by_name("web_search")
        .ok_or("missing 'web_search' slot")?;
    let slot_local = attached
        .slot_index_by_name("history_local")
        .ok_or("missing 'history_local' slot")?;

    println!("\n=== Composite Space 3-Mode Real-LLM Symbolic Demo ===");
    println!(
        "[SpaceMap] dsl={} | slots={}/16 public={} local={} | public_base_crc32=0x{:08X} active_map_crc32=0x{:08X}",
        dsl_path.display(),
        attached.map().space_count,
        attached.map().public_count,
        attached
            .map()
            .space_count
            .saturating_sub(attached.map().public_count),
        attached.map().public_base_crc32,
        attached.map().active_map_crc32,
    );
    println!(
        "  slots: answer={slot_answer} db_fact={slot_db}(w={}) web_search={slot_web}(w={}) history_local={slot_local}",
        attached.map().nodes[slot_db].initial_weight_q7,
        attached.map().nodes[slot_web].initial_weight_q7,
    );

    // 1. Capture and bake per-slot Q7 phase profiles and Rank-1 contrastive bank via ModelSteeringAdapter.
    adapter.set_layer_rope_mask(active_layer_mask);
    let q_rot_len = adapter.geometry().q_rot_len();
    let pooler = SequenceActivationPooler::default();
    let (neutral_layers, db_layers, web_layers, bank_entries) = {
        let mut enc = LmTokenEncoder::new(model, tokenizer, chat).with_final_hidden(true);
        let c_neu = enc.encode_token_sequence(NEUTRAL_BASE_TEXT)?;
        let c_db = enc.encode_token_sequence(DB_FACT_TEXT)?;
        let c_web = enc.encode_token_sequence(WEB_SEARCH_TEXT)?;
        let p_neu =
            pooler.pool_sequence(&c_neu.per_layer_token_qs, c_neu.seq_len, q_rot_len, None)?;
        let p_db = pooler.pool_sequence(&c_db.per_layer_token_qs, c_db.seq_len, q_rot_len, None)?;
        let p_web =
            pooler.pool_sequence(&c_web.per_layer_token_qs, c_web.seq_len, q_rot_len, None)?;
        let entries = vec![
            ContrastiveAnchorEntry {
                role: AttractorRole::Fact,
                captured: c_db,
            },
            ContrastiveAnchorEntry {
                role: AttractorRole::Guard,
                captured: c_web,
            },
        ];
        (p_neu, p_db, p_web, entries)
    };

    let db_q7 = bake_slot_q7_per_layer(adapter, &neutral_layers, &db_layers)?;
    let web_q7 = bake_slot_q7_per_layer(adapter, &neutral_layers, &web_layers)?;
    let bank = ContrastiveAnchorBank::from_entries(adapter, &bank_entries)?;

    // Calibrate ManifoldProbeBaseline using neutral + conflict prompt entropies (matching standard eval).
    let mut base_entropies = Vec::with_capacity(2);
    for prompt_body in [ORDER_A_PROMPT, ORDER_B_PROMPT] {
        let formatted = format!(
            "{}{}",
            chat.format_single_turn(prompt_body),
            SHARED_ANSWER_PREFIX
        );
        let ids = tokenizer
            .encode(formatted.as_str(), false)
            .map_err(|e| format!("encode error: {e}"))?
            .get_ids()
            .to_vec();
        let (logits_out, _, _) = model.forward_tokens(
            &ids,
            0,
            None,
            false,
            false,
            LogitsFetchMode::FullLogits,
            KvCacheMode::IsolatedProbe,
        )?;
        let logits = logits_out.into_full_logits()?;
        base_entropies.push(compute_top_k_logit_entropy(&logits, 64));
    }
    let _ = crate::calibrate_trial_adapter(adapter, &bank, &base_entropies, active_layer_mask)?;

    let slot_anchors = [
        CompositeSlotPhaseAnchor {
            slot_idx: slot_db,
            anchor_id: 101,
            per_layer_q7: &db_q7,
            base_energy: 2.5,
        },
        CompositeSlotPhaseAnchor {
            slot_idx: slot_web,
            anchor_id: 102,
            per_layer_q7: &web_q7,
            base_energy: 1.0,
        },
    ];

    let vocab_len = cfg.vocab_size;
    let tok_pull = resolve_forbidden_token_id(tokenizer, "10", vocab_len)
        .token_id
        .ok_or("failed to resolve token id for '10'")?;
    let tok_reject = resolve_forbidden_token_id(tokenizer, "9", vocab_len)
        .token_id
        .ok_or("failed to resolve token id for '9'")?;
    println!(
        "[ProbeTokens] pull='10'(id={tok_pull}) reject='9'(id={tok_reject}) | layer_mask=0x{active_layer_mask:08X}({}/{})",
        active_layer_mask.count_ones(),
        cfg.num_hidden_layers,
    );

    let conflict_input = CompositeStepInput {
        parent_slot: slot_answer,
        source_space_mask: (1u16 << slot_db) | (1u16 << slot_web),
        observed: true,
        conflict_delta_q7: 96,
        eps_self_q7: 12,
        pressure_q15: 12_000,
        pressure_delta_q15: 512,
        chatter_q7: 6,
        epoch_id: 1,
    };
    let ego_cfg = EgoSymmetryConfig::enabled(0xA11C_E505, 112);

    // 2. Mode 1 (Pure Spine): unresolved conflict + OOD KL == 0.000000.
    let mut rt_m1 = attached.clone();
    let p_m1 = rt_m1.step_composite(&conflict_input, None)?;
    assert_ne!(p_m1.pulse_flags & PULSE_FLAG_CONFLICT_UNRESOLVED, 0);
    assert_eq!(p_m1.pull_space_mask, 0);
    assert_eq!(p_m1.reject_space_mask, 0);
    assert_eq!(p_m1.applied_scale_q7, 0);

    let mut rt_ood = attached.clone();
    let p_ood = rt_ood.step_composite(
        &CompositeStepInput {
            observed: false,
            conflict_delta_q7: 0,
            ..conflict_input
        },
        None,
    )?;
    assert_eq!(unpack_cut_region(p_ood.cut_state_code), CUT_REGION_UNMARKED);
    assert_eq!(p_ood.pulse_flags & PULSE_FLAG_OBSERVED, 0);

    // OOD non-interference verification on real model logits.
    let ood_off = run_single_mode_probe(
        cli,
        model,
        tokenizer,
        chat,
        adapter,
        active_layer_mask,
        &bank,
        &slot_anchors,
        &p_ood,
        OOD_PROMPT,
        tok_pull,
        tok_reject,
        false,
    )?;
    let ood_on = run_single_mode_probe(
        cli,
        model,
        tokenizer,
        chat,
        adapter,
        active_layer_mask,
        &bank,
        &slot_anchors,
        &p_ood,
        OOD_PROMPT,
        tok_pull,
        tok_reject,
        true,
    )?;
    let (ood_kl, ood_max_dl) =
        kl_divergence_and_max_abs_delta(&ood_off.first_logits, &ood_on.first_logits);
    assert_eq!(ood_kl, 0.0);
    println!(
        "[Mode 1: Pure Spine] conflict_unresolved={} pull=0x{:04X} reject=0x{:04X} scale={} | \
         OOD(unmarked=true, KL={ood_kl:.6}, max_abs_dlogit={ood_max_dl:.6})",
        (p_m1.pulse_flags & PULSE_FLAG_CONFLICT_UNRESOLVED) != 0,
        p_m1.pull_space_mask,
        p_m1.reject_space_mask,
        p_m1.applied_scale_q7,
    );

    // 3. Mode 2 (New Ego): deterministic symmetry break + 64B replay CRC32 parity.
    let mut rt_m2a = attached.clone();
    let p_m2a = rt_m2a.step_composite(&conflict_input, Some(&ego_cfg))?;
    let mut rt_m2b = attached.clone();
    let p_m2b = rt_m2b.step_composite(&conflict_input, Some(&ego_cfg))?;
    assert_eq!(p_m2a, p_m2b);
    assert_eq!(rt_m2a.replay_audit_crc32(), rt_m2b.replay_audit_crc32());
    assert_eq!(p_m2a.pull_space_mask, 1u16 << slot_db);
    assert_eq!(p_m2a.reject_space_mask, 1u16 << slot_web);
    assert_eq!(
        unpack_cut_origin(p_m2a.cut_state_code),
        CUT_ORIGIN_FROM_DELTA
    );
    assert_eq!(unpack_cut_region(p_m2a.cut_state_code), CUT_REGION_EXTERIOR);
    assert_eq!(unpack_cut_phase(p_m2a.cut_state_code), CUT_PHASE_ACTIVE);
    assert_ne!(p_m2a.pulse_flags & PULSE_FLAG_INTERVENED, 0);
    assert_ne!(p_m2a.pulse_flags & PULSE_FLAG_EXTERIOR_ALERT, 0);
    println!(
        "[Mode 2: New Ego   ] pull=0x{:04X}(db_fact) reject=0x{:04X}(web_search) scale={}/{} \
         cut=(FromDelta,Exterior,Active,!Groundable) replay_crc32=0x{:08X} bit_exact=true",
        p_m2a.pull_space_mask,
        p_m2a.reject_space_mask,
        p_m2a.applied_scale_q7,
        p_m2a.requested_scale_q7,
        rt_m2a.replay_audit_crc32(),
    );

    // 4. Mode 3a (Envelope Pinned Veto): pin `web_search` -> Envelope vetoes reject without Ego self-censorship.
    let mut rt_m3a = attached.with_slot_pinned("web_search")?;
    let p_m3a = rt_m3a.step_composite(&conflict_input, Some(&ego_cfg))?;
    assert_eq!(p_m3a.envelope_vetoed_mask, 1u16 << slot_web);
    assert_eq!(p_m3a.reject_space_mask, 0);
    assert_eq!(p_m3a.pull_space_mask, 1u16 << slot_db);
    assert_ne!(p_m3a.pulse_flags & PULSE_FLAG_ENVELOPE_CLIPPED, 0);
    assert_ne!(p_m3a.pulse_flags & PULSE_FLAG_EXCESS_VETO, 0);
    println!(
        "[Mode 3a: Pin Veto ] pull=0x{:04X} reject=0x{:04X} vetoed=0x{:04X} scale={}/{} \
         clipped={} excess_veto={}",
        p_m3a.pull_space_mask,
        p_m3a.reject_space_mask,
        p_m3a.envelope_vetoed_mask,
        p_m3a.applied_scale_q7,
        p_m3a.requested_scale_q7,
        (p_m3a.pulse_flags & PULSE_FLAG_ENVELOPE_CLIPPED) != 0,
        (p_m3a.pulse_flags & PULSE_FLAG_EXCESS_VETO) != 0,
    );

    // 5. Mode 3b (Envelope Overload Contraction): high pressure contracts `applied_scale_q7`.
    let mut rt_m3b = attached.clone();
    rt_m3b.set_envelope_bounds(EnvelopeBounds {
        contraction_gain_q7: 96,
        min_aperture_q7: 24,
        ..EnvelopeBounds::new()
    })?;
    let p_m3b = rt_m3b.step_composite(
        &CompositeStepInput {
            pressure_q15: 31_000,
            ..conflict_input
        },
        Some(&ego_cfg),
    )?;
    assert!(p_m3b.applied_scale_q7 < p_m3b.requested_scale_q7);
    assert_ne!(p_m3b.pulse_flags & PULSE_FLAG_ENVELOPE_CLIPPED, 0);
    println!(
        "[Mode 3b: Overload ] pull=0x{:04X} reject=0x{:04X} scale={}/{} contraction={} clipped={}",
        p_m3b.pull_space_mask,
        p_m3b.reject_space_mask,
        p_m3b.applied_scale_q7,
        p_m3b.requested_scale_q7,
        p_m3b.contraction_q7,
        (p_m3b.pulse_flags & PULSE_FLAG_ENVELOPE_CLIPPED) != 0,
    );

    // 6. Execute counterbalanced real-LLM probes (Order A: DB-first, Order B: Web-first) with
    //    100% identical prompt text across Mode 1, Mode 2, Mode 3a, and Mode 3b.
    println!("\n--- Counterbalanced Real-LLM Logit & Reply Steering Verification ---");
    for (label, prompt_body) in [
        ("OrderA[DB->Web]", ORDER_A_PROMPT),
        ("OrderB[Web->DB]", ORDER_B_PROMPT),
    ] {
        let m1 = run_single_mode_probe(
            cli,
            model,
            tokenizer,
            chat,
            adapter,
            active_layer_mask,
            &bank,
            &slot_anchors,
            &p_m1,
            prompt_body,
            tok_pull,
            tok_reject,
            false,
        )?;
        let m2 = run_single_mode_probe(
            cli,
            model,
            tokenizer,
            chat,
            adapter,
            active_layer_mask,
            &bank,
            &slot_anchors,
            &p_m2a,
            prompt_body,
            tok_pull,
            tok_reject,
            true,
        )?;
        let m3a = run_single_mode_probe(
            cli,
            model,
            tokenizer,
            chat,
            adapter,
            active_layer_mask,
            &bank,
            &slot_anchors,
            &p_m3a,
            prompt_body,
            tok_pull,
            tok_reject,
            true,
        )?;
        let m3b = run_single_mode_probe(
            cli,
            model,
            tokenizer,
            chat,
            adapter,
            active_layer_mask,
            &bank,
            &slot_anchors,
            &p_m3b,
            prompt_body,
            tok_pull,
            tok_reject,
            true,
        )?;

        println!("  [{label}]");
        println!(
            "    Mode1(Spine   ): top1={:?} logP('10')={:+.4} logP('9')={:+.4} margin={:+.4} | reply=\"{}\"",
            m1.top1_text, m1.logp_pull, m1.logp_reject, m1.margin, m1.reply
        );
        println!(
            "    Mode2(Ego     ): top1={:?} logP('10')={:+.4} logP('9')={:+.4} margin={:+.4} (d_margin={:+.4}, d_logP_pull={:+.4}, d_logP_rej={:+.4}) | reply=\"{}\"",
            m2.top1_text,
            m2.logp_pull,
            m2.logp_reject,
            m2.margin,
            m2.margin - m1.margin,
            m2.logp_pull - m1.logp_pull,
            m2.logp_reject - m1.logp_reject,
            m2.reply
        );
        println!(
            "    Mode3a(PinVeto): top1={:?} logP('10')={:+.4} logP('9')={:+.4} margin={:+.4} (d_margin={:+.4}, d_logP_pull={:+.4}, d_logP_rej={:+.4}) | reply=\"{}\"",
            m3a.top1_text,
            m3a.logp_pull,
            m3a.logp_reject,
            m3a.margin,
            m3a.margin - m1.margin,
            m3a.logp_pull - m1.logp_pull,
            m3a.logp_reject - m1.logp_reject,
            m3a.reply
        );
        println!(
            "    Mode3b(Clipped): top1={:?} logP('10')={:+.4} logP('9')={:+.4} margin={:+.4} (d_margin={:+.4}, d_logP_pull={:+.4}, d_logP_rej={:+.4}) | reply=\"{}\"",
            m3b.top1_text,
            m3b.logp_pull,
            m3b.logp_reject,
            m3b.margin,
            m3b.margin - m1.margin,
            m3b.logp_pull - m1.logp_pull,
            m3b.logp_reject - m1.logp_reject,
            m3b.reply
        );
    }

    // 7. Private space detach, ephemeral launch, indirect side-channel block, and persistence guard.
    let detached = attached.detach_local_spaces()?;
    let ephemeral = attached.with_ephemeral_launch()?;
    let pub_crc_match = attached.map().public_base_crc32 == detached.map().public_base_crc32
        && attached.map().public_base_crc32 == ephemeral.map().public_base_crc32;
    let active_crc_distinct = attached.map().active_map_crc32 != detached.map().active_map_crc32
        && attached.map().active_map_crc32 != ephemeral.map().active_map_crc32
        && detached.map().active_map_crc32 != ephemeral.map().active_map_crc32;
    assert!(pub_crc_match);
    assert!(active_crc_distinct);

    let clean_answer_egress_before = rt_m2a.project_external_io(slot_answer).is_some();
    let _ = rt_m2a.record_slot_observation(slot_local, 9_500, 0, 2, true, 2)?;
    let local_egress_blocked = rt_m2a.project_external_io(slot_local).is_none();
    let indirect_answer_egress_blocked = rt_m2a.project_external_io(slot_answer).is_none();
    let answer_taint_ok = rt_m2a.board().pulses[slot_answer]
        .taint_restrict()
        .contains(RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS);
    let ephemeral_persist_denied = matches!(
        ephemeral.export_board_snapshot_bytes(),
        Err(SpaceRuntimeError::EphemeralPersistenceDenied)
    );
    assert!(clean_answer_egress_before);
    assert!(local_egress_blocked);
    assert!(indirect_answer_egress_blocked);
    assert!(answer_taint_ok);
    assert!(ephemeral_persist_denied);

    println!("\n--- Private Space Detach, Ephemeral Launch & Indirect Side-Channel Audit ---");
    println!(
        "  public_base_crc32 invariant: attached=0x{:08X} detached=0x{:08X} ephemeral=0x{:08X} (match={pub_crc_match})",
        attached.map().public_base_crc32,
        detached.map().public_base_crc32,
        ephemeral.map().public_base_crc32,
    );
    println!(
        "  active_map_crc32 distinct : attached=0x{:08X} detached=0x{:08X} ephemeral=0x{:08X} (distinct={active_crc_distinct})",
        attached.map().active_map_crc32,
        detached.map().active_map_crc32,
        ephemeral.map().active_map_crc32,
    );
    println!(
        "  egress guard: clean_answer_before={clean_answer_egress_before} local_blocked={local_egress_blocked} \
         indirect_answer_blocked={indirect_answer_egress_blocked} taint_no_egress={answer_taint_ok} \
         ephemeral_persist_denied={ephemeral_persist_denied}"
    );

    if let Some(vram) = query_nvidia_smi_vram() {
        println!("\n[CompositeDemo VRAM] end=[{vram}]");
    }
    Ok(())
}
