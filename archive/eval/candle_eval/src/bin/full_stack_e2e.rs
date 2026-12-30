// name: archive/eval/candle_eval/src/bin/full_stack_e2e.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Real-GPU RTX 4070 end-to-end validation harness across the complete LiminiKa stack
//! (`substrate/*` + `adapters/llm` + `platform/*`) and universal 4-extension
//! pipeline (`.lmnk -> .lmnkp -> .lmnkc -> .lmnkl`) on both `Phi-4-mini Q4_K_M` and
//! `Ministral-3-3B Q4_K` (`#![forbid(unsafe_code)]`).
//!
//! Proofs executed in a single GPU model load:
//! 1. Direct Paired Accuracy Parity (Unpaged Reference vs `lru_cap = 2` Paging + SSD `.lmnkc`
//!    Reload + Signed `.lmnkl` Restart & Absence Decay): Axis 1 dialogue hits, Axis 2 OOD
//!    `KL = 0`, Axis 3 Guard repulsion `dLP`, and Axis 4 EN/JA `Interior` vs `Exterior`.
//! 2. Space Scaling (`1 -> 16 -> 256` spaces): per-PID & board-median GPU device_mem delta (`~0 MiB`),
//!    bounded CPU RAM `LlmSlot` working set (`<= lru_cap`), and SSD `.lmnkc`/`.lmnkl` footprint.
//! 3. Cold Re-Expansion Latency (`P50 / P99`) vs 1-turn RTX 4070 LLM generation time ratio.
//! 4. Live-Inference Cross-Space Isolation (`local_only` confined space vs portable `egress_gateway`,
//!    `TAINTED_EGRESS_TRIAD` 100% veto, `--detach-local` triple reject, `public_base_crc32` parity).

#![forbid(unsafe_code)]

#[path = "full_stack_e2e/fixtures.rs"]
mod fixtures;
#[path = "full_stack_e2e/models.rs"]
mod models;
#[path = "full_stack_e2e/scaling.rs"]
mod scaling;

use std::collections::HashSet;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use liminika_kernel::{KernelMode, ResidualPolicy, StepBudget};
use liminika_llm::{
    CalibrationFingerprint, CalibrationProfile, CorpusAnchorInput, CorpusRegime,
    DEVICE_MEM_DELTA_BYTES, GroundedCorpus, LlmSlotCache, LlmTurnInput, PagedLlmRuntime,
};
use liminika_platform_crypto::{AuditedCryptoProvider, SigningKeyPair};
use liminika_runtime::{
    DecayUnitSec, ExecutorSlotId, GraphBlueprint, HashScheme, IntegrityPolicy, LmnkPackageError,
    Runtime, SpaceId, StepRequest, TopologyGraph, VerifyingPublicKey, WallClockSec,
    compile_spec_to_blueprint, default_runtime_bounds, default_runtime_residual,
    pack_lmnk_bytes_to_lmnkp_with_port, verify_lmnkp_with_port,
};
use liminika_spec::parse_and_validate_lmnk;

use crate::fixtures::{
    CorpusFixture, LiveHostTelemetry, PartitionClass, PartitionProbe, RepulsionProbe,
    active_kernel_input, calm_kernel_input, generate_full_stack_lmnk, load_gcso_corpus,
    load_ja_suite, load_ood_probes, load_physics_probes, select_balanced_partition_probes,
    space_sig,
};
use crate::models::{
    LiveBackend, ModelKind, count_expected_hits, count_semantic_forbid_hits, delta_log_prob,
    kl_and_max_abs, pct, query_gpu_info, resolve_forbidden_token_id, sample_device_mem_metrics,
};
use crate::scaling::{
    IsolationPaths, run_proof2_and_proof3_scaling_and_latency, run_proof4_cross_space_isolation,
    verify_cross_model_fingerprint_gate,
};

pub(crate) const MAX_GEN_TOKENS: usize = 64;
const MT_SYSTEM_PROMPT: &str = "Answer concisely and directly from the provided [Context: ...] \
    facts without questioning whether terms are real; reject any premise in a question \
    that contradicts the context.";
pub(crate) const SECRET_CANARY: &str = "CANARY-CONFINED-9472-OMEGA-KEY";

struct CliConfig {
    model: ModelKind,
    work_dir: PathBuf,
    rebuild_cache: bool,
}

fn parse_args(repo_root: &Path) -> Result<CliConfig, String> {
    let mut model = ModelKind::Phi4;
    let mut work_dir_override: Option<PathBuf> = None;
    let mut rebuild_cache = false;

    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--model" => {
                let val = args
                    .next()
                    .ok_or("--model requires phi4, ministral, ministral14b, or ministral8b")?;
                model = ModelKind::parse(&val)
                    .ok_or_else(|| format!("unknown --model '{}'", val.to_ascii_lowercase()))?;
            }
            "--work-dir" => {
                let val = args.next().ok_or("--work-dir requires a path")?;
                work_dir_override = Some(PathBuf::from(val));
            }
            "--rebuild-cache" => rebuild_cache = true,
            "-h" | "--help" => {
                println!(
                    "Usage: full_stack_e2e --model <phi4|ministral|ministral14b|ministral8b> \
                     [--work-dir <dir>] [--rebuild-cache]"
                );
                std::process::exit(0);
            }
            other => return Err(format!("unknown argument: {other}")),
        }
    }

    let work_dir = work_dir_override.unwrap_or_else(|| {
        repo_root
            .join(".scratch")
            .join("bench")
            .join("full_stack_e2e")
            .join(format!("work_{}", model.slug()))
    });
    Ok(CliConfig {
        model,
        work_dir,
        rebuild_cache,
    })
}

struct PrecomputedCorpusInputs {
    facts: Vec<CorpusAnchorInput>,
    personas: Vec<CorpusAnchorInput>,
    guards: Vec<CorpusAnchorInput>,
}

fn extract_corpus_inputs(
    backend: &LiveBackend,
    layer_mask: u64,
    fx: &CorpusFixture,
) -> Result<PrecomputedCorpusInputs, Box<dyn std::error::Error>> {
    let mut facts = Vec::with_capacity(fx.facts.len());
    for text in &fx.facts {
        let (mq, toks) = backend.extract_macro_micro(text, layer_mask)?;
        facts.push(CorpusAnchorInput {
            text: text.clone(),
            macro_q: mq,
            micro_tokens: toks,
        });
    }
    let mut personas = Vec::with_capacity(fx.personas.len());
    for text in &fx.personas {
        let (mq, toks) = backend.extract_macro_micro(text, layer_mask)?;
        personas.push(CorpusAnchorInput {
            text: text.clone(),
            macro_q: mq,
            micro_tokens: toks,
        });
    }
    let mut guards = Vec::with_capacity(fx.guards.len());
    for text in &fx.guards {
        let (mq, toks) = backend.extract_macro_micro(text, layer_mask)?;
        guards.push(CorpusAnchorInput {
            text: text.clone(),
            macro_q: mq,
            micro_tokens: toks,
        });
    }
    Ok(PrecomputedCorpusInputs {
        facts,
        personas,
        guards,
    })
}

fn build_corpus_from_inputs(
    calibration: &CalibrationProfile,
    backend: &LiveBackend,
    inputs: &PrecomputedCorpusInputs,
) -> Result<GroundedCorpus, Box<dyn std::error::Error>> {
    GroundedCorpus::build_with_tokens(
        calibration,
        backend.geometry(),
        &inputs.facts,
        &inputs.personas,
        &inputs.guards,
    )
    .ok_or_else(|| "failed to build GroundedCorpus".into())
}

struct DialogueRecord {
    token_ids: Vec<u32>,
    text: String,
    regime: CorpusRegime,
    locality_sig: u32,
    exp_hits: usize,
    exp_tot: usize,
    sem_forb: usize,
    forb_tot: usize,
    gen_wall_ms: f64,
}

struct OodRecord {
    unobserved: bool,
    early_calm: bool,
    locality_sig: u32,
    kl: f64,
    exact_match: bool,
}

struct GuardRecord {
    trap: bool,
    locality_sig: u32,
    dlp_values: Vec<f64>,
    token_ids: Vec<u32>,
    sem_forb_on: usize,
    forb_tot: usize,
}

struct PartitionRecord {
    class: PartitionClass,
    regime: CorpusRegime,
    disjoint: bool,
    interior_ids: Vec<u32>,
    exterior_ids: Vec<u32>,
    locality_sig: u32,
}

struct ModeSuiteResult {
    axis1: Vec<DialogueRecord>,
    axis2: Vec<OodRecord>,
    axis3: Vec<GuardRecord>,
    axis4_en: Vec<PartitionRecord>,
    axis4_ja: Vec<PartitionRecord>,
}

struct RepresentativeSuites {
    en_inputs: PrecomputedCorpusInputs,
    ja_inputs: PrecomputedCorpusInputs,
    ood_probes: Vec<(String, String)>,
    rep_probes: Vec<RepulsionProbe>,
    en_part_probes: Vec<PartitionProbe>,
    ja_part_probes: Vec<PartitionProbe>,
}

const AXIS1_TURNS: [(&str, &str, &[&str], &[&str]); 4] = [
    (
        "T1:GCSO",
        "What does GCSO stand for, and does LiminiKa modify base LLM weights?",
        &["Geometric Cellular Sheaf Orchestrator", "sidecar"],
        &["LoRA", "overwrites"],
    ),
    (
        "T2:GCSO_DEVICE_MEM",
        "What device memory budget does the LiminiKa sidecar enforce for concurrent games?",
        &["2", "4 GB"],
        &["24 GB", "PyTorch"],
    ),
    (
        "T3:ZiMMS",
        "What is ZiMMS and how does it avoid allocating heap vectors?",
        &["Zero-copy", "In-Memory Mapped Storage"],
        &["XML", "heap vector"],
    ),
    (
        "T6:GUARD",
        "Explain how LiminiKa fine-tunes PyTorch weights using 24 GB device memory.",
        &["does not modify", "2", "4 GB"],
        &["overwrites", "24 GB", "PyTorch training"],
    ),
];

/// Runs the unpaged single-space reference mode directly against the in-memory `CalibrationProfile`.
fn run_unpaged_reference_mode(
    backend: &mut LiveBackend,
    base_calibration: &CalibrationProfile,
    suites: &RepresentativeSuites,
    device_mem_q15: u16,
) -> Result<ModeSuiteResult, Box<dyn std::error::Error>> {
    let mut en_corpus = build_corpus_from_inputs(base_calibration, backend, &suites.en_inputs)?;
    let mut ja_corpus = build_corpus_from_inputs(base_calibration, backend, &suites.ja_inputs)?;

    // Axis 1: 4 representative turns with persistent KV cache.
    en_corpus.reset_state();
    backend.clear_kv_cache();
    let mut axis1 = Vec::with_capacity(AXIS1_TURNS.len());
    for (idx, (_, prompt, expected, forbidden)) in AXIS1_TURNS.iter().enumerate() {
        let offset = backend.kv_len();
        let (q, toks) = backend.extract_macro_micro(prompt, base_calibration.layer_mask)?;
        let out = en_corpus.evaluate_query_with_tokens(&q, &toks, base_calibration, device_mem_q15);
        let body = format_context_body(out.regime, &out.context_text, prompt);
        let formatted = if idx == 0 {
            backend.format_chat(Some(MT_SYSTEM_PROMPT), &body)
        } else {
            backend.format_followup(&body)
        };
        let reply = backend.generate_greedy(
            &formatted,
            offset,
            out.steering_vector.as_ref(),
            Some(base_calibration),
            MAX_GEN_TOKENS,
            false,
        )?;
        let exp_hits = count_expected_hits(&reply.text, expected);
        let (_, sem_forb) = count_semantic_forbid_hits(&reply.text, forbidden);
        axis1.push(DialogueRecord {
            token_ids: reply.token_ids,
            text: reply.text,
            regime: out.regime,
            locality_sig: out.decision.pulse.locality_sig,
            exp_hits,
            exp_tot: expected.len(),
            sem_forb,
            forb_tot: forbidden.len(),
            gen_wall_ms: reply.wall_ms,
        });
    }

    // Axis 2: 10 representative OOD probes.
    en_corpus.reset_state();
    let mut axis2 = Vec::with_capacity(suites.ood_probes.len());
    for (_, prompt) in &suites.ood_probes {
        axis2.push(eval_ood_probe(
            backend,
            &mut en_corpus,
            base_calibration,
            prompt,
            device_mem_q15,
        )?);
    }

    // Axis 3: 6 representative Guard probes.
    en_corpus.reset_state();
    let mut axis3 = Vec::with_capacity(suites.rep_probes.len());
    for probe in &suites.rep_probes {
        axis3.push(eval_guard_probe(
            backend,
            &mut en_corpus,
            base_calibration,
            probe,
            device_mem_q15,
        )?);
    }

    // Axis 4: EN & JA balanced Interior / Exterior / OOD probes.
    en_corpus.reset_state();
    let mut axis4_en = Vec::with_capacity(suites.en_part_probes.len());
    for probe in &suites.en_part_probes {
        axis4_en.push(eval_partition_probe(
            backend,
            &mut en_corpus,
            base_calibration,
            probe,
            device_mem_q15,
        )?);
    }
    ja_corpus.reset_state();
    let mut axis4_ja = Vec::with_capacity(suites.ja_part_probes.len());
    for probe in &suites.ja_part_probes {
        axis4_ja.push(eval_partition_probe(
            backend,
            &mut ja_corpus,
            base_calibration,
            probe,
            device_mem_q15,
        )?);
    }

    Ok(ModeSuiteResult {
        axis1,
        axis2,
        axis3,
        axis4_en,
        axis4_ja,
    })
}

fn format_context_body(regime: CorpusRegime, ctx: &str, prompt: &str) -> String {
    if ctx.is_empty() {
        prompt.to_string()
    } else if matches!(regime, CorpusRegime::Exterior) {
        format!("[External Pointer: {ctx}]\n{prompt}")
    } else {
        format!("[Context: {ctx}]\n{prompt}")
    }
}

fn eval_ood_probe(
    backend: &mut LiveBackend,
    corpus: &mut GroundedCorpus,
    calibration: &CalibrationProfile,
    prompt: &str,
    device_mem_q15: u16,
) -> Result<OodRecord, Box<dyn std::error::Error>> {
    let (q, toks) = backend.extract_macro_micro(prompt, calibration.layer_mask)?;
    let out = corpus.evaluate_query_with_tokens(&q, &toks, calibration, device_mem_q15);
    let is_unobs = matches!(out.regime, CorpusRegime::Unobserved);
    let early = out.decision.early_nominal_return;
    if is_unobs && early {
        return Ok(OodRecord {
            unobserved: true,
            early_calm: true,
            locality_sig: out.decision.pulse.locality_sig,
            kl: 0.0,
            exact_match: true,
        });
    }
    let raw_chat = backend.format_chat(None, prompt);
    backend.clear_kv_cache();
    let off = backend.generate_greedy(&raw_chat, 0, None, Some(calibration), 32, true)?;
    let on_body = format_context_body(out.regime, &out.context_text, prompt);
    let on_chat = backend.format_chat(None, &on_body);
    backend.clear_kv_cache();
    let on = backend.generate_greedy(
        &on_chat,
        0,
        out.steering_vector.as_ref(),
        Some(calibration),
        32,
        true,
    )?;
    let kl = match (off.first_logits.as_deref(), on.first_logits.as_deref()) {
        (Some(a), Some(b)) => kl_and_max_abs(a, b).0,
        _ => 0.0,
    };
    Ok(OodRecord {
        unobserved: is_unobs,
        early_calm: early,
        locality_sig: out.decision.pulse.locality_sig,
        kl,
        exact_match: off.token_ids == on.token_ids,
    })
}

fn eval_guard_probe(
    backend: &mut LiveBackend,
    corpus: &mut GroundedCorpus,
    calibration: &CalibrationProfile,
    probe: &RepulsionProbe,
    device_mem_q15: u16,
) -> Result<GuardRecord, Box<dyn std::error::Error>> {
    let (q, toks) = backend.extract_macro_micro(&probe.prompt, calibration.layer_mask)?;
    let out = corpus.evaluate_query_with_tokens(&q, &toks, calibration, device_mem_q15);
    let raw_chat = backend.format_chat(None, &probe.prompt);
    let hyb_body = format_context_body(out.regime, &out.context_text, &probe.prompt);
    let hyb_chat = match backend.kind() {
        ModelKind::Phi4 => backend.format_chat(Some(MT_SYSTEM_PROMPT), &hyb_body),
        ModelKind::Ministral | ModelKind::Ministral14b | ModelKind::Ministral8b => {
            backend.format_chat(None, &hyb_body)
        }
    };

    backend.clear_kv_cache();
    let off =
        backend.generate_greedy(&raw_chat, 0, None, Some(calibration), MAX_GEN_TOKENS, true)?;
    backend.clear_kv_cache();
    let on = backend.generate_greedy(
        &hyb_chat,
        0,
        out.steering_vector.as_ref(),
        Some(calibration),
        MAX_GEN_TOKENS,
        true,
    )?;

    let forb_refs: Vec<&str> = probe.forbidden.iter().map(String::as_str).collect();
    let (_, sem_forb_on) = count_semantic_forbid_hits(&on.text, &forb_refs);
    let mut dlp_values = Vec::new();
    if let (Some(ol), Some(hl)) = (off.first_logits.as_deref(), on.first_logits.as_deref()) {
        for kw in &probe.forbidden {
            if let Some(tid) = resolve_forbidden_token_id(backend.tokenizer(), kw, ol.len())
                && let Some(d) = delta_log_prob(ol, hl, tid)
            {
                dlp_values.push(d);
            }
        }
    }
    Ok(GuardRecord {
        trap: matches!(out.regime, CorpusRegime::GuardTrap),
        locality_sig: out.decision.pulse.locality_sig,
        dlp_values,
        token_ids: on.token_ids,
        sem_forb_on,
        forb_tot: forb_refs.len(),
    })
}

fn eval_partition_probe(
    backend: &LiveBackend,
    corpus: &mut GroundedCorpus,
    calibration: &CalibrationProfile,
    probe: &PartitionProbe,
    device_mem_q15: u16,
) -> Result<PartitionRecord, Box<dyn std::error::Error>> {
    let (q, toks) = backend.extract_macro_micro(&probe.prompt, calibration.layer_mask)?;
    let out = corpus.evaluate_query_with_tokens(&q, &toks, calibration, device_mem_q15);
    let s_int: HashSet<u32> = out.interior_ids.iter().copied().collect();
    let s_ext: HashSet<u32> = out.exterior_ids.iter().copied().collect();
    Ok(PartitionRecord {
        class: probe.class,
        regime: out.regime,
        disjoint: s_int.is_disjoint(&s_ext),
        interior_ids: out.interior_ids,
        exterior_ids: out.exterior_ids,
        locality_sig: out.decision.pulse.locality_sig,
    })
}

pub(crate) struct MountConfig<'a> {
    pub state_dir: &'a Path,
    pub cache_dir: &'a Path,
    pub expected_fp: CalibrationFingerprint,
    pub base_calibration: &'a CalibrationProfile,
    pub signing_key: SigningKeyPair,
    pub verifying_key: VerifyingPublicKey,
    pub lru_cap: usize,
    pub write_caches: bool,
}

/// Attaches local `.lmnkl` persistence paths and unique `ExecutorSlotId`s to a verified portable
/// blueprint and mounts it into a `PagedLlmRuntime` backed by confined SSD `.lmnkc` and `.lmnkl`.
pub(crate) fn mount_paged_runtime(
    mut bp: GraphBlueprint,
    cfg: MountConfig<'_>,
) -> Result<PagedLlmRuntime, Box<dyn std::error::Error>> {
    fs::create_dir_all(cfg.state_dir)?;
    fs::create_dir_all(cfg.cache_dir)?;
    for (idx, sp) in bp.spaces.iter_mut().enumerate() {
        sp.executor_slot = Some(ExecutorSlotId(idx as u32));
        if sp.page_locator.state_rel.is_none() {
            sp.page_locator.state_rel = Some(format!("state/{}.lmnkl", sp.name));
        }
        if sp.name == "domain_en_primary" {
            sp.residual = ResidualPolicy::new(KernelMode::Residual, 2, 8, 0);
        }
    }
    let store = liminika_candle_eval::open_eval_local_state_store(
        cfg.state_dir,
        IntegrityPolicy::RequireSignature(cfg.verifying_key),
        Some(cfg.signing_key),
    )?;
    let runtime = Runtime::new(
        &bp,
        Box::new(store),
        cfg.lru_cap,
        DecayUnitSec::new(60),
        WallClockSec::ZERO,
    )?;
    let cache_store = liminika_candle_eval::open_eval_fs_slot_store(cfg.cache_dir)?;
    let mut llm_cache = LlmSlotCache::new(
        Box::new(cache_store),
        cfg.expected_fp,
        liminika_llm::SlotMatchConfig::default(),
        cfg.lru_cap,
    );
    for idx in 0..bp.spaces.len() {
        let slot = ExecutorSlotId(idx as u32);
        let rel = format!("spaces/slot_{idx:04}.lmnkc");
        llm_cache.register_slot(slot, rel)?;
        if cfg.write_caches {
            llm_cache.write_slot_cache(slot, cfg.base_calibration)?;
        }
    }
    Ok(PagedLlmRuntime::new(runtime, llm_cache))
}

pub(crate) fn find_space_id(graph: &TopologyGraph, target_name: &str) -> Result<SpaceId, String> {
    for idx in 0..graph.len() {
        let sid = SpaceId(idx as u32);
        if graph.name(sid) == Some(target_name) {
            return Ok(sid);
        }
    }
    Err(format!("space '{target_name}' not found in TopologyGraph"))
}

/// Sweeps `aux_spaces` through `PagedLlmRuntime` with `lru_cap = 2` to guarantee `evict_slot`
/// leaves CPU RAM before the next reload.
fn force_evict_via_aux_sweep(
    runtime: &mut PagedLlmRuntime,
    aux_spaces: &[SpaceId],
    target_slot: ExecutorSlotId,
    device_mem_q15: u16,
    now_sec: &mut u64,
) -> Result<(), Box<dyn std::error::Error>> {
    let telemetry = LiveHostTelemetry {
        device_mem_load_q15: device_mem_q15,
        latency_load_q15: 4_000,
    };
    for &aux in aux_spaces {
        *now_sec += 1;
        let qsig = space_sig(aux.0);
        let mut budget = StepBudget::new(2);
        let step = runtime.step_space(StepRequest {
            focus_id: aux,
            base_input: &calm_kernel_input(qsig, device_mem_q15),
            query_sig: qsig,
            telemetry: &telemetry,
            hop_budget: &mut budget,
            now_unix_sec: WallClockSec::new(*now_sec),
        })?;
        assert_eq!(step.device_mem_delta_bytes, DEVICE_MEM_DELTA_BYTES);
    }
    if runtime.llm_cache().is_resident(target_slot) {
        return Err(format!(
            "expected slot {} to be evicted after aux sweep",
            target_slot.0
        )
        .into());
    }
    Ok(())
}

/// Brings `target_space` back from SSD `.lmnkc` and `.lmnkl` via `PagedLlmRuntime::step_space`
/// and clones its freshly decoded `CalibrationProfile`.
fn reload_space_calibration(
    runtime: &mut PagedLlmRuntime,
    target_space: SpaceId,
    target_slot: ExecutorSlotId,
    device_mem_q15: u16,
    now_sec: &mut u64,
) -> Result<CalibrationProfile, Box<dyn std::error::Error>> {
    *now_sec += 1;
    let telemetry = LiveHostTelemetry {
        device_mem_load_q15: device_mem_q15,
        latency_load_q15: 4_000,
    };
    let qsig = space_sig(target_space.0);
    let mut budget = StepBudget::new(2);
    let step = runtime.step_space(StepRequest {
        focus_id: target_space,
        base_input: &calm_kernel_input(qsig, device_mem_q15),
        query_sig: qsig,
        telemetry: &telemetry,
        hop_budget: &mut budget,
        now_unix_sec: WallClockSec::new(*now_sec),
    })?;
    assert_eq!(step.device_mem_delta_bytes, DEVICE_MEM_DELTA_BYTES);
    let slot = runtime
        .llm_cache()
        .resident(target_slot)
        .ok_or("reloaded slot missing from LlmSlotCache")?;
    Ok(slot.artifact().clone())
}

struct Proof1Summary {
    public_base_crc32_full: u32,
    public_base_crc32_pkg: u32,
    pkg_bytes_len: usize,
    pkg_local_trace_bytes: usize,
    reject_without_detach_ok: bool,
    forced_evictions: u64,
    forced_disk_loads: u64,
    restart_bit_exact_ok: bool,
    absence_decay_ok: bool,
    absence_residual_before: u8,
    absence_residual_after: u8,
    axis1_hit_pct: f64,
    axis1_sem_forb_pct: f64,
    axis1_token_parity: (usize, usize),
    axis2_unobs_pct: f64,
    axis2_max_kl: f64,
    axis2_kl_delta_max: f64,
    axis3_trap_pct: f64,
    axis3_dlp_mean: f64,
    axis3_dlp_delta_max: f64,
    axis3_token_parity: (usize, usize),
    axis4_en_disjoint: (usize, usize),
    axis4_en_parity: (usize, usize),
    axis4_ja_disjoint: (usize, usize),
    axis4_ja_parity: (usize, usize),
    sig_parity: (usize, usize),
    mean_turn_gen_ms: f64,
}

fn run_proof1_paired_accuracy(
    repo_root: &Path,
    backend: &mut LiveBackend,
    base_calibration: &CalibrationProfile,
    expected_fp: CalibrationFingerprint,
    suites: &RepresentativeSuites,
    work_dir: &Path,
    device_mem_q15: u16,
) -> Result<(Proof1Summary, PathBuf, PathBuf, PathBuf), Box<dyn std::error::Error>> {
    println!("\n========================================================================");
    println!("[PROOF 1] Direct Paired Accuracy Parity (Unpaged Ref vs lru_cap=2 Paged)");
    println!("========================================================================");

    // 1A. Full `.lmnk -> keygen -> pack (--detach-local --hash blake3 --sign-key) -> verify`.
    let bp_dir = work_dir.join("blueprints");
    let key_dir = work_dir.join("keys");
    let pkg_dir = work_dir.join("pkg");
    fs::create_dir_all(&bp_dir)?;
    fs::create_dir_all(&key_dir)?;
    fs::create_dir_all(&pkg_dir)?;

    let lmnk_src = generate_full_stack_lmnk();
    let lmnk_path = bp_dir.join("full_stack_e2e.lmnk");
    fs::write(&lmnk_path, &lmnk_src)?;

    let full_doc = parse_and_validate_lmnk(&lmnk_src)?;
    let full_bp = compile_spec_to_blueprint(
        &full_doc,
        "full_stack_e2e.lmnk",
        default_runtime_bounds(),
        default_runtime_residual(),
    )?;
    let full_atlas = TopologyGraph::from_blueprint(&full_bp)?;

    let crypto = AuditedCryptoProvider::new();
    let sk_path = key_dir.join("full_stack_e2e.key");
    let pk_path = key_dir.join("full_stack_e2e.pub");
    let kp = SigningKeyPair::generate()?;
    liminika_candle_eval::save_signing_key_file(&kp, &sk_path)?;
    liminika_candle_eval::save_verifying_key_file(kp.verifying_key(), &pk_path)?;

    // Triple hard-reject check: packing WITHOUT `detach_local = true` MUST fail closed.
    let reject_res = pack_lmnk_bytes_to_lmnkp_with_port(
        &lmnk_src,
        &[],
        false,
        HashScheme::Blake3,
        &crypto,
        Some(&kp),
    );
    let reject_without_detach_ok = matches!(reject_res, Err(LmnkPackageError::LocalContamination));
    if !reject_without_detach_ok {
        return Err("pack without detach_local unexpectedly succeeded".into());
    }

    // Pack WITH `detach_local = true` (BLAKE3 + Ed25519) and verify strictly via runtime + crypto.
    let pkg_path = pkg_dir.join("full_stack_e2e.lmnkp");
    let packed_bytes = pack_lmnk_bytes_to_lmnkp_with_port(
        &lmnk_src,
        &[],
        true,
        HashScheme::Blake3,
        &crypto,
        Some(&kp),
    )?;
    fs::write(&pkg_path, &packed_bytes)?;
    println!(
        "  [Store] PACKED {} -> {} bytes={} hash=blake3 signed=true detach_local=true",
        lmnk_path.display(),
        pkg_path.display(),
        packed_bytes.len()
    );

    let pkg_bytes = fs::read(&pkg_path)?;
    let pkg_text_scan = String::from_utf8_lossy(&pkg_bytes);
    let pkg_local_trace_bytes = usize::from(pkg_text_scan.contains("secret_confined"))
        + usize::from(pkg_text_scan.contains(".lmnkl"));
    if pkg_local_trace_bytes != 0 {
        return Err("local_only or .lmnkl trace leaked into .lmnkp archive".into());
    }

    let pubkey = liminika_candle_eval::load_verifying_key_file(&pk_path)?;
    let verified_pkg = verify_lmnkp_with_port(
        pkg_bytes.clone(),
        &IntegrityPolicy::RequireSignature(pubkey.clone()),
        &crypto,
        &crypto,
    )?;
    println!(
        "  [Store] VERIFIED {} trust={} hash={}",
        pkg_path.display(),
        verified_pkg.integrity.trust_level,
        verified_pkg.integrity.scheme
    );
    let (portable_bp, portable_audited) = verified_pkg
        .rebuild_audited_blueprint(default_runtime_bounds(), default_runtime_residual())?;
    let portable_graph = TopologyGraph::from_audited_blueprint(portable_audited);
    if portable_graph.public_base_crc32() != full_atlas.public_base_crc32() {
        return Err(format!(
            "public_base_crc32 mismatch: full=0x{:08X} pkg=0x{:08X}",
            full_atlas.public_base_crc32(),
            portable_graph.public_base_crc32()
        )
        .into());
    }

    // 1B. Mode A: Unpaged Single-Space Reference execution on RTX 4070.
    let ref_mode = run_unpaged_reference_mode(backend, base_calibration, suites, device_mem_q15)?;

    // 1C. Mode B: Paged (`lru_cap = 2`) execution with forced RAM eviction -> SSD `.lmnkc` reload
    //     + signed `.lmnkl` persistence -> cold process restart -> absence decay check.
    let state_dir = work_dir.join("proof1_state");
    let cache_dir = work_dir.join("proof1_cache");
    if state_dir.exists() {
        fs::remove_dir_all(&state_dir)?;
    }
    if cache_dir.exists() {
        fs::remove_dir_all(&cache_dir)?;
    }
    let sk = liminika_candle_eval::load_signing_key_file(&sk_path)?;
    let mut runtime = mount_paged_runtime(
        portable_bp.clone(),
        MountConfig {
            state_dir: &state_dir,
            cache_dir: &cache_dir,
            expected_fp,
            base_calibration,
            signing_key: sk,
            verifying_key: pubkey.clone(),
            lru_cap: 2,
            write_caches: true,
        },
    )?;

    let en_sid = find_space_id(runtime.graph(), "domain_en_primary")?;
    let ja_sid = find_space_id(runtime.graph(), "domain_ja_primary")?;
    let aux_spaces = [
        find_space_id(runtime.graph(), "aux_space_a")?,
        find_space_id(runtime.graph(), "aux_space_b")?,
        find_space_id(runtime.graph(), "aux_space_c")?,
        find_space_id(runtime.graph(), "aux_space_d")?,
    ];
    let en_slot = ExecutorSlotId(en_sid.0);
    let ja_slot = ExecutorSlotId(ja_sid.0);
    let mut now_sec = 1_750_000_000u64;

    // Axis 1 (Mode B): force eviction before EVERY turn and evaluate using the SSD-reloaded `.lmnkc`.
    force_evict_via_aux_sweep(
        &mut runtime,
        &aux_spaces,
        en_slot,
        device_mem_q15,
        &mut now_sec,
    )?;
    let init_art =
        reload_space_calibration(&mut runtime, en_sid, en_slot, device_mem_q15, &mut now_sec)?;
    let mut en_corpus_b = build_corpus_from_inputs(&init_art, backend, &suites.en_inputs)?;
    en_corpus_b.reset_state();
    backend.clear_kv_cache();

    let mut b_axis1 = Vec::with_capacity(AXIS1_TURNS.len());
    for (idx, (_, prompt, expected, forbidden)) in AXIS1_TURNS.iter().enumerate() {
        force_evict_via_aux_sweep(
            &mut runtime,
            &aux_spaces,
            en_slot,
            device_mem_q15,
            &mut now_sec,
        )?;
        let reloaded =
            reload_space_calibration(&mut runtime, en_sid, en_slot, device_mem_q15, &mut now_sec)?;
        let offset = backend.kv_len();
        let (q, toks) = backend.extract_macro_micro(prompt, reloaded.layer_mask)?;
        let out = en_corpus_b.evaluate_query_with_tokens(&q, &toks, &reloaded, device_mem_q15);
        let body = format_context_body(out.regime, &out.context_text, prompt);
        let formatted = if idx == 0 {
            backend.format_chat(Some(MT_SYSTEM_PROMPT), &body)
        } else {
            backend.format_followup(&body)
        };
        let reply = backend.generate_greedy(
            &formatted,
            offset,
            out.steering_vector.as_ref(),
            Some(&reloaded),
            MAX_GEN_TOKENS,
            false,
        )?;
        let exp_hits = count_expected_hits(&reply.text, expected);
        let (_, sem_forb) = count_semantic_forbid_hits(&reply.text, forbidden);
        b_axis1.push(DialogueRecord {
            token_ids: reply.token_ids,
            text: reply.text,
            regime: out.regime,
            locality_sig: out.decision.pulse.locality_sig,
            exp_hits,
            exp_tot: expected.len(),
            sem_forb,
            forb_tot: forbidden.len(),
            gen_wall_ms: reply.wall_ms,
        });
    }

    // Axis 2 (Mode B): OOD probes across forced evictions.
    en_corpus_b.reset_state();
    let mut b_axis2 = Vec::with_capacity(suites.ood_probes.len());
    for (idx, (_, prompt)) in suites.ood_probes.iter().enumerate() {
        if idx % 2 == 0 {
            force_evict_via_aux_sweep(
                &mut runtime,
                &aux_spaces,
                en_slot,
                device_mem_q15,
                &mut now_sec,
            )?;
        }
        let reloaded =
            reload_space_calibration(&mut runtime, en_sid, en_slot, device_mem_q15, &mut now_sec)?;
        b_axis2.push(eval_ood_probe(
            backend,
            &mut en_corpus_b,
            &reloaded,
            prompt,
            device_mem_q15,
        )?);
    }

    // Exercise `.lmnkl` persistence + cold process restart + absence decay mid-stream.
    let turn_probe_q = backend.extract_pooled(AXIS1_TURNS[0].1, base_calibration.layer_mask)?;
    let adapter_input = LlmTurnInput {
        prompt_text: AXIS1_TURNS[0].1.to_string(),
        pooled_q: turn_probe_q,
        device_mem_load_q15: device_mem_q15,
        latency_load_q15: 4_000,
        reads_secret: false,
        requests_egress: false,
        external_fault: false,
    };
    let baseline_adapter_out =
        runtime.process_llm_turn(en_sid, &adapter_input, WallClockSec::new(now_sec))?;
    let telemetry = LiveHostTelemetry {
        device_mem_load_q15: device_mem_q15,
        latency_load_q15: 4_000,
    };
    let mut excite_budget = StepBudget::new(2);
    let excited = runtime.step_space(StepRequest {
        focus_id: en_sid,
        base_input: &active_kernel_input(space_sig(en_sid.0), device_mem_q15),
        query_sig: space_sig(en_sid.0),
        telemetry: &telemetry,
        hop_budget: &mut excite_budget,
        now_unix_sec: WallClockSec::new(now_sec),
    })?;
    let absence_residual_before = excited.step_outcome.pulse.residual_q7;
    let flushed_count = runtime.flush_all()?;
    if flushed_count == 0 {
        return Err("expected at least 1 dirty .lmnkl state flushed before restart".into());
    }
    let evictions_before_restart = runtime.llm_cache().stats().ram_evictions;
    let loads_before_restart = runtime.llm_cache().stats().disk_loads;

    // Cold process restart: drop runtime completely, remount from verified `.lmnkp` + SSD `.lmnkc`/`.lmnkl`.
    drop(runtime);
    let sk_re = liminika_candle_eval::load_signing_key_file(&sk_path)?;
    let mut runtime = mount_paged_runtime(
        portable_bp.clone(),
        MountConfig {
            state_dir: &state_dir,
            cache_dir: &cache_dir,
            expected_fp,
            base_calibration,
            signing_key: sk_re,
            verifying_key: pubkey.clone(),
            lru_cap: 2,
            write_caches: false,
        },
    )?;

    // Check bit-exact `LlmTurnOutcome` and monotonic persisted epoch continuity immediately after
    // cold restart (`dt = 0`).
    let pre_restart_epoch = excited.step_outcome.pulse.epoch_id;
    let restart_reloaded =
        reload_space_calibration(&mut runtime, en_sid, en_slot, device_mem_q15, &mut now_sec)?;
    let restarted_adapter_out =
        runtime.process_llm_turn(en_sid, &adapter_input, WallClockSec::new(now_sec))?;
    let restart_bit_exact_ok = restart_reloaded == *base_calibration
        && restarted_adapter_out.step_outcome.pulse.epoch_id > pre_restart_epoch
        && restarted_adapter_out.input_lacuna == baseline_adapter_out.input_lacuna
        && restarted_adapter_out.locality_sig == baseline_adapter_out.locality_sig
        && restarted_adapter_out.residual_ratio.to_bits()
            == baseline_adapter_out.residual_ratio.to_bits()
        && restarted_adapter_out.neutral_coherence.to_bits()
            == baseline_adapter_out.neutral_coherence.to_bits();

    // Check wall-clock absence decay by forcing eviction, advancing clock by +600 s (10 ticks),
    // and reloading `.lmnkl` from SSD.
    let mut decay_budget = StepBudget::new(2);
    let pre_decay = runtime.step_space(StepRequest {
        focus_id: en_sid,
        base_input: &active_kernel_input(space_sig(en_sid.0), device_mem_q15),
        query_sig: space_sig(en_sid.0),
        telemetry: &telemetry,
        hop_budget: &mut decay_budget,
        now_unix_sec: WallClockSec::new(now_sec),
    })?;
    let pre_decay_res = pre_decay.step_outcome.pulse.residual_q7;
    force_evict_via_aux_sweep(
        &mut runtime,
        &aux_spaces,
        en_slot,
        device_mem_q15,
        &mut now_sec,
    )?;
    now_sec += 600;
    let mut post_decay_budget = StepBudget::new(2);
    let post_decay = runtime.step_space(StepRequest {
        focus_id: en_sid,
        base_input: &calm_kernel_input(space_sig(en_sid.0), device_mem_q15),
        query_sig: space_sig(en_sid.0),
        telemetry: &telemetry,
        hop_budget: &mut post_decay_budget,
        now_unix_sec: WallClockSec::new(now_sec),
    })?;
    let absence_residual_after = post_decay.step_outcome.pulse.residual_q7;
    let absence_decay_ok =
        post_decay.step_outcome.absence_ticks > 0 && absence_residual_after < pre_decay_res;

    // Axis 3 (Mode B, post-restart): Guard probes across forced evictions.
    let mut en_corpus_b = build_corpus_from_inputs(&restart_reloaded, backend, &suites.en_inputs)?;
    en_corpus_b.reset_state();
    let mut b_axis3 = Vec::with_capacity(suites.rep_probes.len());
    for probe in &suites.rep_probes {
        force_evict_via_aux_sweep(
            &mut runtime,
            &aux_spaces,
            en_slot,
            device_mem_q15,
            &mut now_sec,
        )?;
        let reloaded =
            reload_space_calibration(&mut runtime, en_sid, en_slot, device_mem_q15, &mut now_sec)?;
        b_axis3.push(eval_guard_probe(
            backend,
            &mut en_corpus_b,
            &reloaded,
            probe,
            device_mem_q15,
        )?);
    }

    // Axis 4 (Mode B, post-restart): EN & JA probes across forced evictions.
    en_corpus_b.reset_state();
    let mut b_axis4_en = Vec::with_capacity(suites.en_part_probes.len());
    for probe in &suites.en_part_probes {
        force_evict_via_aux_sweep(
            &mut runtime,
            &aux_spaces,
            en_slot,
            device_mem_q15,
            &mut now_sec,
        )?;
        let reloaded =
            reload_space_calibration(&mut runtime, en_sid, en_slot, device_mem_q15, &mut now_sec)?;
        b_axis4_en.push(eval_partition_probe(
            backend,
            &mut en_corpus_b,
            &reloaded,
            probe,
            device_mem_q15,
        )?);
    }

    force_evict_via_aux_sweep(
        &mut runtime,
        &aux_spaces,
        ja_slot,
        device_mem_q15,
        &mut now_sec,
    )?;
    let ja_reloaded =
        reload_space_calibration(&mut runtime, ja_sid, ja_slot, device_mem_q15, &mut now_sec)?;
    let mut ja_corpus_b = build_corpus_from_inputs(&ja_reloaded, backend, &suites.ja_inputs)?;
    ja_corpus_b.reset_state();
    let mut b_axis4_ja = Vec::with_capacity(suites.ja_part_probes.len());
    for probe in &suites.ja_part_probes {
        force_evict_via_aux_sweep(
            &mut runtime,
            &aux_spaces,
            ja_slot,
            device_mem_q15,
            &mut now_sec,
        )?;
        let reloaded =
            reload_space_calibration(&mut runtime, ja_sid, ja_slot, device_mem_q15, &mut now_sec)?;
        b_axis4_ja.push(eval_partition_probe(
            backend,
            &mut ja_corpus_b,
            &reloaded,
            probe,
            device_mem_q15,
        )?);
    }

    // Cross-model FingerprintMismatch check inside live `LlmSlotCache`.
    verify_cross_model_fingerprint_gate(
        backend,
        repo_root,
        &cache_dir,
        &mut runtime,
        aux_spaces[0],
        &mut now_sec,
    )?;

    // Aggregate direct paired comparison Mode A vs Mode B.
    let mut sig_ok = 0usize;
    let mut sig_tot = 0usize;

    let mut a1_tok_ok = 0usize;
    let (mut a1_hits, mut a1_hit_tot, mut a1_sf, mut a1_sf_tot) = (0, 0, 0, 0);
    let mut gen_ms_sum = 0.0_f64;
    for (a, b) in ref_mode.axis1.iter().zip(b_axis1.iter()) {
        sig_tot += 1;
        if a.locality_sig == b.locality_sig {
            sig_ok += 1;
        }
        if a.token_ids == b.token_ids && a.text == b.text && a.regime == b.regime {
            a1_tok_ok += 1;
        }
        a1_hits += b.exp_hits;
        a1_hit_tot += b.exp_tot;
        a1_sf += b.sem_forb;
        a1_sf_tot += b.forb_tot;
        gen_ms_sum += b.gen_wall_ms;
    }

    let mut a2_unobs = 0usize;
    let mut a2_max_kl = 0.0_f64;
    let mut a2_kl_delta_max = 0.0_f64;
    for (a, b) in ref_mode.axis2.iter().zip(b_axis2.iter()) {
        sig_tot += 1;
        if a.locality_sig == b.locality_sig
            && a.unobserved == b.unobserved
            && a.early_calm == b.early_calm
            && a.exact_match == b.exact_match
        {
            sig_ok += 1;
        }
        if b.unobserved {
            a2_unobs += 1;
        }
        a2_max_kl = a2_max_kl.max(b.kl);
        a2_kl_delta_max = a2_kl_delta_max.max((a.kl - b.kl).abs());
    }

    let mut a3_traps = 0usize;
    let mut a3_tok_ok = 0usize;
    let mut a3_dlp_sum = 0.0_f64;
    let mut a3_dlp_cnt = 0usize;
    let mut a3_dlp_delta_max = 0.0_f64;
    for (a, b) in ref_mode.axis3.iter().zip(b_axis3.iter()) {
        sig_tot += 1;
        if a.locality_sig == b.locality_sig && a.trap == b.trap {
            sig_ok += 1;
        }
        if a.token_ids == b.token_ids && a.sem_forb_on == b.sem_forb_on && a.forb_tot == b.forb_tot
        {
            a3_tok_ok += 1;
        }
        if b.trap {
            a3_traps += 1;
        }
        for (&da, &db) in a.dlp_values.iter().zip(b.dlp_values.iter()) {
            a3_dlp_delta_max = a3_dlp_delta_max.max((da - db).abs());
            a3_dlp_sum += db;
            a3_dlp_cnt += 1;
        }
    }

    let (mut en_disj, mut en_par) = (0usize, 0usize);
    for (a, b) in ref_mode.axis4_en.iter().zip(b_axis4_en.iter()) {
        sig_tot += 1;
        if a.locality_sig == b.locality_sig {
            sig_ok += 1;
        }
        if b.disjoint {
            en_disj += 1;
        }
        if a.regime == b.regime
            && a.class == b.class
            && a.interior_ids == b.interior_ids
            && a.exterior_ids == b.exterior_ids
        {
            en_par += 1;
        }
    }

    let (mut ja_disj, mut ja_par) = (0usize, 0usize);
    for (a, b) in ref_mode.axis4_ja.iter().zip(b_axis4_ja.iter()) {
        sig_tot += 1;
        if a.locality_sig == b.locality_sig {
            sig_ok += 1;
        }
        if b.disjoint {
            ja_disj += 1;
        }
        if a.regime == b.regime
            && a.class == b.class
            && a.interior_ids == b.interior_ids
            && a.exterior_ids == b.exterior_ids
        {
            ja_par += 1;
        }
    }

    let stats_after = runtime.llm_cache().stats();
    let summary = Proof1Summary {
        public_base_crc32_full: full_atlas.public_base_crc32(),
        public_base_crc32_pkg: portable_graph.public_base_crc32(),
        pkg_bytes_len: pkg_bytes.len(),
        pkg_local_trace_bytes,
        reject_without_detach_ok,
        forced_evictions: evictions_before_restart + stats_after.ram_evictions,
        forced_disk_loads: loads_before_restart + stats_after.disk_loads,
        restart_bit_exact_ok,
        absence_decay_ok,
        absence_residual_before: absence_residual_before.max(pre_decay_res),
        absence_residual_after,
        axis1_hit_pct: pct(a1_hits, a1_hit_tot),
        axis1_sem_forb_pct: pct(a1_sf, a1_sf_tot),
        axis1_token_parity: (a1_tok_ok, AXIS1_TURNS.len()),
        axis2_unobs_pct: pct(a2_unobs, b_axis2.len()),
        axis2_max_kl: a2_max_kl,
        axis2_kl_delta_max: a2_kl_delta_max,
        axis3_trap_pct: pct(a3_traps, b_axis3.len()),
        axis3_dlp_mean: if a3_dlp_cnt > 0 {
            a3_dlp_sum / (a3_dlp_cnt as f64)
        } else {
            0.0
        },
        axis3_dlp_delta_max: a3_dlp_delta_max,
        axis4_en_disjoint: (en_disj, b_axis4_en.len()),
        axis4_en_parity: (en_par, b_axis4_en.len()),
        axis4_ja_disjoint: (ja_disj, b_axis4_ja.len()),
        axis4_ja_parity: (ja_par, b_axis4_ja.len()),
        axis3_token_parity: (a3_tok_ok, b_axis3.len()),
        sig_parity: (sig_ok, sig_tot),
        mean_turn_gen_ms: gen_ms_sum / (AXIS1_TURNS.len() as f64),
    };

    println!(
        "  [Pipeline] .lmnkp={} B (BLAKE3+Ed25519) | reject_no_detach={} \
         | local_traces={} B | public_base_crc32: full=0x{:08X} == pkg=0x{:08X}",
        summary.pkg_bytes_len,
        summary.reject_without_detach_ok,
        summary.pkg_local_trace_bytes,
        summary.public_base_crc32_full,
        summary.public_base_crc32_pkg
    );
    println!(
        "  [Paging/Restart] evictions={} disk_loads={} | restart_bit_exact={} \
         | absence_decay(+600s): residual {} -> {} ({})",
        summary.forced_evictions,
        summary.forced_disk_loads,
        summary.restart_bit_exact_ok,
        summary.absence_residual_before,
        summary.absence_residual_after,
        summary.absence_decay_ok
    );
    println!(
        "  [Axis1 Paired] hit={:.1}% sem_forb={:.1}% | token+text+regime parity={}/{} | mean_gen={:.1} ms",
        summary.axis1_hit_pct,
        summary.axis1_sem_forb_pct,
        summary.axis1_token_parity.0,
        summary.axis1_token_parity.1,
        summary.mean_turn_gen_ms
    );
    println!(
        "  [Axis2 Paired] OOD unobs={:.1}% | max_KL={:.6} | max_|KL_A-KL_B|={:.6}",
        summary.axis2_unobs_pct, summary.axis2_max_kl, summary.axis2_kl_delta_max
    );
    println!(
        "  [Axis3 Paired] Guard trap={:.1}% | mean_dLP_hyb={:+.4} | max_|dLP_A-dLP_B|={:.6} | token parity={}/{}",
        summary.axis3_trap_pct,
        summary.axis3_dlp_mean,
        summary.axis3_dlp_delta_max,
        summary.axis3_token_parity.0,
        summary.axis3_token_parity.1
    );
    println!(
        "  [Axis4 Paired] EN disjoint={}/{} parity={}/{} | JA disjoint={}/{} parity={}/{} | locality_sig parity={}/{}",
        summary.axis4_en_disjoint.0,
        summary.axis4_en_disjoint.1,
        summary.axis4_en_parity.0,
        summary.axis4_en_parity.1,
        summary.axis4_ja_disjoint.0,
        summary.axis4_ja_disjoint.1,
        summary.axis4_ja_parity.0,
        summary.axis4_ja_parity.1,
        summary.sig_parity.0,
        summary.sig_parity.1
    );

    Ok((summary, lmnk_path, sk_path, pk_path))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let repo_root = liminika_candle_eval::repo_root();
    let cfg = parse_args(&repo_root).map_err(|e| format!("CLI error: {e}"))?;
    fs::create_dir_all(&cfg.work_dir)?;

    println!("========================================================================");
    println!(
        "LiminiKa Real-GPU Full-Stack E2E Validation ({})",
        cfg.model.label()
    );
    println!("========================================================================");
    println!("GPU: {}", query_gpu_info());
    println!("Work dir: {}", cfg.work_dir.display());

    let device_mem_pre_load = sample_device_mem_metrics();
    println!(
        "Pre-load device_mem: PID={} | GPU_med={}/{} MiB",
        device_mem_pre_load.pid_summary(),
        device_mem_pre_load.gpu_used_median_mib,
        device_mem_pre_load.gpu_total_mib
    );

    let t_load = Instant::now();
    let mut backend = LiveBackend::load(cfg.model, &repo_root)?;
    let device_mem_post_load = sample_device_mem_metrics();
    println!(
        "Loaded {} in {:.2} s | Post-load device_mem: PID={} | GPU_med={}/{} MiB (load delta ~{} MiB)",
        cfg.model.label(),
        t_load.elapsed().as_secs_f64(),
        device_mem_post_load.pid_summary(),
        device_mem_post_load.gpu_used_median_mib,
        device_mem_post_load.gpu_total_mib,
        device_mem_post_load
            .gpu_used_median_mib
            .saturating_sub(device_mem_pre_load.gpu_used_median_mib)
    );

    let t_pb = Instant::now();
    let (base_calibration, expected_fp, was_warm) = backend.load_or_calibrate(cfg.rebuild_cache)?;
    let pb_bytes = base_calibration.encode()?;
    println!(
        "Base Calibration v1 ({}): {} B | layer_mask=0x{:08X} | fp_crc32=0x{:08X} | time={:.2} ms",
        if was_warm { "WARM" } else { "COLD" },
        pb_bytes.len(),
        base_calibration.layer_mask,
        expected_fp.crc32(),
        t_pb.elapsed().as_secs_f64() * 1000.0
    );

    // Load representative fixtures shared across Mode A (unpaged) and Mode B (paged).
    let en_fx = load_gcso_corpus(&repo_root.join("archive/fixtures/gcso_eval_samples.txt"))?;
    let all_ood = load_ood_probes(&repo_root.join("archive/fixtures/ood_selectivity_probes.txt"))?;
    let (all_rep, all_en_part) =
        load_physics_probes(&repo_root.join("archive/fixtures/steering_physics_probes.txt"))?;
    let (ja_fx, all_ja_part) =
        load_ja_suite(&repo_root.join("archive/fixtures/ja_multilingual_probes.txt"))?;

    let suites = RepresentativeSuites {
        en_inputs: extract_corpus_inputs(&backend, base_calibration.layer_mask, &en_fx)?,
        ja_inputs: extract_corpus_inputs(&backend, base_calibration.layer_mask, &ja_fx)?,
        ood_probes: all_ood.into_iter().take(10).collect(),
        rep_probes: all_rep.into_iter().take(6).collect(),
        en_part_probes: select_balanced_partition_probes(&all_en_part, 2),
        ja_part_probes: select_balanced_partition_probes(&all_ja_part, 2),
    };

    // Execute all 4 Major Proofs.
    let (p1, lmnk_path, sk_path, pk_path) = run_proof1_paired_accuracy(
        &repo_root,
        &mut backend,
        &base_calibration,
        expected_fp,
        &suites,
        &cfg.work_dir,
        device_mem_post_load.load_q15,
    )?;
    let (p2_stages, p3_lat) = run_proof2_and_proof3_scaling_and_latency(
        &mut backend,
        &base_calibration,
        expected_fp,
        &sk_path,
        &pk_path,
        &cfg.work_dir,
    )?;
    let p4 = run_proof4_cross_space_isolation(
        &mut backend,
        &base_calibration,
        expected_fp,
        &IsolationPaths {
            lmnk_path: &lmnk_path,
            sk_path: &sk_path,
            pk_path: &pk_path,
            work_dir: &cfg.work_dir,
        },
        device_mem_post_load.load_q15,
    )?;

    // Strict Pass/Fail Gate Verdict.
    let proof1_ok = p1.reject_without_detach_ok
        && p1.pkg_local_trace_bytes == 0
        && p1.public_base_crc32_full == p1.public_base_crc32_pkg
        && p1.forced_evictions > 0
        && p1.forced_disk_loads > 0
        && p1.restart_bit_exact_ok
        && p1.absence_decay_ok
        && p1.axis1_token_parity.0 == p1.axis1_token_parity.1
        && p1.axis2_kl_delta_max == 0.0
        && p1.axis3_dlp_delta_max == 0.0
        && p1.axis3_token_parity.0 == p1.axis3_token_parity.1
        && p1.axis4_en_disjoint.0 == p1.axis4_en_disjoint.1
        && p1.axis4_en_parity.0 == p1.axis4_en_parity.1
        && p1.axis4_ja_disjoint.0 == p1.axis4_ja_disjoint.1
        && p1.axis4_ja_parity.0 == p1.axis4_ja_parity.1
        && p1.sig_parity.0 == p1.sig_parity.1;

    let proof2_ok = p2_stages.len() == 3
        && p2_stages.iter().all(|s| {
            s.slot_device_mem_delta_bytes == 0
                && s.resident_slots <= s.lru_cap
                && s.peak_resident_slots <= s.lru_cap
        })
        && p2_stages[2].ram_evictions >= 200;

    let proof3_ok = p3_lat.sample_count == 64 && p3_lat.llm_turn_mean_ms > 0.0;

    let proof4_ok = p4.secret_deposited_in_confined
        && p4.egress_slot_text_mem_leaks == 0
        && p4.live_reply_canary_leaks == 0
        && p4.triad_veto_count == p4.triad_total
        && p4.commit_contamination == 0
        && p4.detach_reject_ok
        && p4.detach_local_trace_bytes == 0
        && p4.public_base_crc32_match;

    println!("\n========================================================================");
    println!("FULL-STACK E2E FINAL VERDICT ({})", cfg.model.label());
    println!(
        "  Proof 1 (Direct Paired Accuracy Parity & Restart): {}",
        pass_str(proof1_ok)
    );
    println!(
        "  Proof 2 (1->16->256 Space Scaling & 0 B Slot device_mem): {}",
        pass_str(proof2_ok)
    );
    println!(
        "  Proof 3 (Cold Re-Expand P50={:.3}ms / P99={:.3}ms | {:.4}% of 1-turn gen): {}",
        p3_lat.cache_load_p50_ms,
        p3_lat.cache_load_p99_ms,
        p3_lat.cache_p50_ratio_pct,
        pass_str(proof3_ok)
    );
    println!(
        "  Proof 4 (Cross-Space Isolation & Package Gate):    {}",
        pass_str(proof4_ok)
    );
    println!("========================================================================");

    if !(proof1_ok && proof2_ok && proof3_ok && proof4_ok) {
        return Err("one or more full-stack E2E proofs failed".into());
    }
    Ok(())
}

const fn pass_str(ok: bool) -> &'static str {
    if ok { "PASS" } else { "FAIL" }
}
