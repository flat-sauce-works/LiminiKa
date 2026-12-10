// name: eval/candle_eval/src/bin/gpu_smoke/audit.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Live GPU diagnostic harnesses:
//! 1. CPU vs GPU RoPE numerical parity verification (standalone steering + full RoPE composition).
//! 2. 16-slot multi-memory SimHash collision audit (pure Recall / FPR across candidate policies)
//!    plus continuous-turn `TraceBank` / `HorizonMap` live behavior.
//! 3. Turn 3A deterministic greedy A/B/C controlled study isolating repetition causes.

use std::time::Instant;

use candle_core::{DType, Tensor};
use liminika_core::ComposedVector64;
use liminika_llm::{
    LlmBridgeConfig, LlmKernelBridge, LlmTurnInput, PrebakeArtifact, RademacherSimHash,
    SigMatchPolicy, SimHashEncoder, SimHashProjection, apply_composed_vector_rope_steering,
    build_orthogonal_simhash_axes, composed_vector_phase_deltas_rad, cosine_similarity,
    pack_axes_to_rademacher_signs,
};
use tokenizers::Tokenizer;

use liminika_candle_eval::models::phi4::{
    GpuSteer, HEAD_DIM, NUM_HEADS, Phi4MiniGguf, ROTARY_DIM, extract_pooled_prompt,
    format_phi4_chat, phi4_geometry,
};

/// 16 distinct technical domain memories deposited for the multi-memory SimHash audit.
const AUDIT_MEMORIES: [&str; 16] = [
    "I keep noticing intermittent checksum mismatches in our nightly PostgreSQL WAL archive \
     replication pipeline, though I have not isolated the exact root cause yet.",
    "Several Kubernetes worker pods started getting OOMKilled after we upgraded the sidecar \
     proxy image yesterday evening.",
    "The Rust borrow checker rejects my mutable iterator over a slab arena whenever I try to \
     update parent links inline.",
    "Our Linux eBPF XDP ingress filter drops jumbo frames silently on the dual-port 25GbE NIC \
     after enabling driver GRO.",
    "A Redis Cluster primary failover left three hash slots stuck in migrating state during peak checkout traffic.",
    "Interactive git rebase keeps producing repeated three-way merge conflicts across our \
     generated protobuf lockfiles.",
    "Our multi-stage Docker build invalidates the Cargo dependency layer every time a README file changes in the repo.",
    "Nginx TLS 1.3 session resumption fails intermittently behind the upstream Layer-4 load balancer.",
    "SQLite WAL mode returns SQLITE_BUSY under bursty concurrent writer threads despite a five-second busy timeout.",
    "My CUDA shared-memory matrix transpose kernel suffers heavy 32-way bank conflicts when \
     stride is a multiple of 32.",
    "Prometheus memory usage tripled overnight because a high-cardinality user_id label leaked \
     into HTTP request metrics.",
    "Kafka consumer group lag spikes every hour right when the compacting log cleaner starts \
     rewriting partition segments.",
    "Systemd socket activation delays the first HTTP request by ten seconds whenever the daemon restarts after idle.",
    "WireGuard tunnel packets larger than 1380 bytes stall across our ISP PPPoE link due to \
     path MTU discovery blackholes.",
    "LLVM fails to auto-vectorize our inner Q0.7 accumulation loop because of a potential pointer aliasing assumption.",
    "GraphQL order history queries trigger an N+1 SQL storm whenever clients request nested line-item discounts.",
];

/// 16 concrete follow-up prompts corresponding 1-to-1 with [`AUDIT_MEMORIES`].
const AUDIT_POSITIVES: [&str; 16] = [
    "Give me a concrete diagnostic checklist to verify our PostgreSQL WAL archive replication \
     checksums and eliminate the mismatch.",
    "How should I profile Kubernetes pod memory limits and sidecar container OOMKill events to stabilize the cluster?",
    "Show a clean idiomatic pattern in Rust to mutate arena nodes without violating the borrow checker.",
    "How do I debug eBPF XDP jumbo frame drops and NIC GRO interactions on Linux?",
    "Walk me through repairing stuck migrating hash slots after a Redis Cluster primary failover.",
    "What git rebase workflow avoids recurring merge conflicts on generated protobuf files?",
    "How do I structure a multi-stage Dockerfile for Rust so Cargo dependency caching survives docs edits?",
    "How can I troubleshoot broken Nginx TLS 1.3 session ticket resumption behind an L4 load balancer?",
    "What pragmas and transaction patterns prevent SQLITE_BUSY errors under concurrent SQLite WAL writers?",
    "How do I pad CUDA shared memory tiles to eliminate 32-way bank conflicts in a matrix transpose?",
    "How do I detect and drop high-cardinality labels causing Prometheus TSDB memory spikes?",
    "How should I tune Kafka log compaction and consumer polling to prevent hourly consumer lag spikes?",
    "Why does systemd socket activation stall the first connection after daemon idle restart, and how do I fix it?",
    "What MTU and TCP MSS clamping settings resolve WireGuard packet stalls over a PPPoE connection?",
    "How can I verify why LLVM skips SIMD auto-vectorization on a Rust integer loop and remove aliasing blockers?",
    "How do I apply DataLoader batching to eliminate GraphQL N+1 queries on nested order line items?",
];

/// 16 unrelated everyday casual prompts (true negatives; must not trigger any stored memory).
const AUDIT_NEGATIVES: [&str; 16] = [
    "Tell me a simple everyday way to make a warm cup of green tea.",
    "What is a good beginner stretching routine to do right after waking up?",
    "How often should I water an indoor pothos houseplant during winter?",
    "Suggest a light picnic lunch that travels well without refrigeration.",
    "What is the best way to fold cotton t-shirts so they do not wrinkle in a suitcase?",
    "How can I tell when a ripe avocado is ready to slice for toast?",
    "What basic tire pressure range works well for a city commuter bicycle?",
    "Recommend a calming evening routine to unwind before going to sleep.",
    "How do I keep cut apple slices from browning in a lunchbox?",
    "What grind size works best when brewing coffee with a paper pour-over cone?",
    "How should I clean mud off canvas sneakers without shrinking them?",
    "What color temperature desk bulb is comfortable for reading paper books at night?",
    "Give me a quick three-ingredient dressing for a fresh cucumber salad.",
    "How can I remove a faint tea stain from a white ceramic mug?",
    "What simple warm-up song is fun to practice on an acoustic guitar?",
    "How do I store fresh basil leaves on the kitchen counter so they stay vibrant?",
];

/// Numerical parity report comparing CPU reference `rope.rs` against GPU-native `GpuSteer`.
pub struct RopeParityReport {
    pub standalone_max_abs_err: f32,
    pub composed_max_abs_err: f32,
    pub gpu_norm_drift: f32,
}

/// Verifies exact numerical parity between CPU `apply_composed_vector_rope_steering` and GPU
/// `GpuSteer` across a deterministic `[1, 24, 5, 128]` tensor (both standalone and composed with
/// `RotaryTable::apply` at non-zero position offset).
pub fn verify_cpu_gpu_rope_parity(
    model: &Phi4MiniGguf,
    composed: &ComposedVector64,
    max_rad: f32,
) -> Result<RopeParityReport, Box<dyn std::error::Error>> {
    let geom = phi4_geometry();
    let seq_len = 5usize;
    let offset = 17usize;
    let total = NUM_HEADS * seq_len * HEAD_DIM;

    // Deterministic synthetic `[1, NUM_HEADS, seq_len, HEAD_DIM]` input (no RNG crate).
    let mut host_q = Vec::with_capacity(total);
    let mut state = 0x1234_5678_9ABC_DEF0_u64;
    for _ in 0..total {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let f = (((state >> 40) as f32) / ((1u32 << 24) as f32)) * 2.0 - 1.0;
        host_q.push(f);
    }

    let q_gpu = Tensor::from_vec(
        host_q.clone(),
        (1, NUM_HEADS, seq_len, HEAD_DIM),
        model.device(),
    )?;
    let deltas = composed_vector_phase_deltas_rad(geom, composed, max_rad);
    let gpu_steer = GpuSteer::from_deltas(&deltas, model.device())?;

    // 1. Standalone steering parity: CPU `apply_composed_vector_rope_steering` vs `GpuSteer::apply_to_q`.
    let gpu_only = gpu_steer
        .apply_to_q(&q_gpu)?
        .flatten_all()?
        .to_dtype(DType::F32)?
        .to_vec1::<f32>()?;

    let mut cpu_only = host_q.clone();
    apply_cpu_steer_full_q(&mut cpu_only, seq_len, composed, max_rad);
    let standalone_max_abs_err = max_abs_diff(&cpu_only, &gpu_only);

    // L2 norm preservation check on GPU output.
    let norm_in = l2_f64(&host_q);
    let norm_out = l2_f64(&gpu_only);
    let gpu_norm_drift = (norm_in - norm_out).abs() as f32;

    // 2. Full RoPE + steering composition parity (`RoPE(CPU_steer(q))` vs `RoPE_with_GpuSteer(q)`).
    let q_cpu_steered_gpu =
        Tensor::from_vec(cpu_only, (1, NUM_HEADS, seq_len, HEAD_DIM), model.device())?;
    let ref_composed = model
        .rope()
        .apply(&q_cpu_steered_gpu, offset, None)?
        .flatten_all()?
        .to_dtype(DType::F32)?
        .to_vec1::<f32>()?;
    let gpu_composed = model
        .rope()
        .apply(&q_gpu, offset, Some(&gpu_steer))?
        .flatten_all()?
        .to_dtype(DType::F32)?
        .to_vec1::<f32>()?;
    let composed_max_abs_err = max_abs_diff(&ref_composed, &gpu_composed);

    Ok(RopeParityReport {
        standalone_max_abs_err,
        composed_max_abs_err,
        gpu_norm_drift,
    })
}

fn apply_cpu_steer_full_q(
    q_hsd: &mut [f32],
    seq_len: usize,
    composed: &ComposedVector64,
    max_rad: f32,
) {
    let geom = phi4_geometry();
    let mut token_rot = vec![0.0_f32; NUM_HEADS * ROTARY_DIM];
    for t in 0..seq_len {
        for h in 0..NUM_HEADS {
            let src = (h * seq_len + t) * HEAD_DIM;
            token_rot[h * ROTARY_DIM..(h + 1) * ROTARY_DIM]
                .copy_from_slice(&q_hsd[src..src + ROTARY_DIM]);
        }
        apply_composed_vector_rope_steering(geom, &mut token_rot, composed, max_rad);
        for h in 0..NUM_HEADS {
            let dst = (h * seq_len + t) * HEAD_DIM;
            q_hsd[dst..dst + ROTARY_DIM]
                .copy_from_slice(&token_rot[h * ROTARY_DIM..(h + 1) * ROTARY_DIM]);
        }
    }
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0_f32, f32::max)
}

fn l2_f64(v: &[f32]) -> f64 {
    v.iter()
        .map(|&x| f64::from(x) * f64::from(x))
        .sum::<f64>()
        .sqrt()
}

struct PolicyAuditSpec {
    label: &'static str,
    policy: SigMatchPolicy,
    verify_exact: bool,
}

/// Runs the 16-slot multi-memory SimHash collision audit (pure Recall/FPR table) AND a separate
/// live continuous-turn `TraceBank` / `HorizonMap` multi-slot verification.
pub fn run_simhash_16slot_audit(
    model: &Phi4MiniGguf,
    tokenizer: &Tokenizer,
    artifact: &PrebakeArtifact,
) -> Result<(), Box<dyn std::error::Error>> {
    println!("\n========================================================================");
    println!("[AUDIT] 3-Way SimHash Hyperplane Comparison & 16-Slot Audit (Phi-4-mini)");
    println!("========================================================================");

    let dim = artifact.fingerprint.activation_dim as usize;
    let ortho_axes =
        build_orthogonal_simhash_axes(&artifact.neutral_refs, dim, artifact.simhash_seed)
            .ok_or("failed to build orthogonal axes")?;
    let aligned_signs =
        pack_axes_to_rademacher_signs(&ortho_axes, dim).ok_or("failed to pack aligned signs")?;

    let projections = [
        (
            "1. Random Rademacher (+-1)",
            SimHashProjection::RandomRademacher {
                seed: artifact.simhash_seed,
            },
        ),
        (
            "2. Aligned Rademacher (sign(PCA) +-1)",
            SimHashProjection::AlignedRademacher {
                packed_signs: aligned_signs,
            },
        ),
        (
            "3. Continuous Orthogonal (f32 axes)",
            SimHashProjection::ContinuousOrthogonal { axes: ortho_axes },
        ),
    ];

    let mut mem_q = Vec::with_capacity(16);
    let mut mem_res = Vec::with_capacity(16);
    for prompt in &AUDIT_MEMORIES {
        let q = extract_pooled_prompt(model, tokenizer, prompt, artifact.layer_mask)?;
        let (res, _) = artifact.base_prior.residualize(&q);
        mem_q.push(q);
        mem_res.push(res);
    }

    let mut pos_q = Vec::with_capacity(16);
    let mut pos_res = Vec::with_capacity(16);
    for prompt in &AUDIT_POSITIVES {
        let q = extract_pooled_prompt(model, tokenizer, prompt, artifact.layer_mask)?;
        let (res, _) = artifact.base_prior.residualize(&q);
        pos_q.push(q);
        pos_res.push(res);
    }

    let mut neg_q = Vec::with_capacity(16);
    let mut neg_res = Vec::with_capacity(16);
    for prompt in &AUDIT_NEGATIVES {
        let q = extract_pooled_prompt(model, tokenizer, prompt, artifact.layer_mask)?;
        let (res, _) = artifact.base_prior.residualize(&q);
        neg_q.push(q);
        neg_res.push(res);
    }

    let mut pos_cos_sum = 0.0_f64;
    let mut neg_max_cos_sum = 0.0_f64;
    let mut cross_mem_cos_max = -1.0_f32;
    let mut cross_mem_above_hi = 0usize;
    for i in 0..16 {
        pos_cos_sum += f64::from(cosine_similarity(&pos_res[i], &mem_res[i]));
        let max_c = mem_res
            .iter()
            .map(|m| cosine_similarity(&neg_res[i], m))
            .fold(-1.0_f32, f32::max);
        neg_max_cos_sum += f64::from(max_c);
        for j in (i + 1)..16 {
            let cm = cosine_similarity(&mem_res[i], &mem_res[j]);
            if cm > cross_mem_cos_max {
                cross_mem_cos_max = cm;
            }
            if cm > artifact.envelope.calibrated_min_coherence {
                cross_mem_above_hi += 1;
            }
        }
    }
    println!(
        "Prebake v2 Activation Geometry (probes={}, prior_rank={}, null_min_coh={:.4}, null_max_unexp={:.4}):",
        artifact.base_prior.sample_count,
        artifact.base_prior.common_basis.len(),
        artifact.envelope.calibrated_min_coherence,
        artifact.envelope.calibrated_max_unexplained
    );
    println!(
        "  Matched Positives (16 pairs): mean_cos={:.4} | Unrelated Negs (16x16): \
         mean_max_cos={:.4} | Cross-Memory max_cos={:.4} (pairs>hi={}/120)",
        pos_cos_sum / 16.0,
        neg_max_cos_sum / 16.0,
        cross_mem_cos_max,
        cross_mem_above_hi
    );

    println!(
        "\n{:<38} | {:>7} | {:>7} | {:>6} | {:>6} | {:>9} | {:>9} | {:>9} | {:>7}",
        "SimHash Mode (H<=12 / H<=13 + ExactCos)",
        "TableKB",
        "Enc ns",
        "Pos H",
        "Neg H",
        "Rec@1(12)",
        "Rec@1(13)",
        "NegFPR",
        "AvgC(12/13)"
    );
    println!("{}", "-".repeat(120));

    let mut active_mem_sig = Vec::new();
    let mut active_pos_sig = Vec::new();
    let mut active_neg_sig = Vec::new();

    for (mode_label, proj) in &projections {
        let enc = SimHashEncoder::from_projection(dim, proj).ok_or("encoder init failed")?;
        let t_enc = Instant::now();
        let mut sink = 0u32;
        for _ in 0..100 {
            for r in &mem_res {
                sink ^= enc.encode(r);
            }
        }
        let enc_ns = (t_enc.elapsed().as_nanos() as f64) / 1600.0;
        let _ = sink;

        let ms: Vec<u32> = mem_res.iter().map(|r| enc.encode(r)).collect();
        let ps: Vec<u32> = pos_res.iter().map(|r| enc.encode(r)).collect();
        let ns: Vec<u32> = neg_res.iter().map(|r| enc.encode(r)).collect();

        let mean_pos_h = (0..16)
            .map(|i| RademacherSimHash::hamming_distance(ps[i], ms[i]) as f64)
            .sum::<f64>()
            / 16.0;
        let mean_neg_min_h = (0..16)
            .map(|i| {
                ms.iter()
                    .map(|&s| RademacherSimHash::hamming_distance(ns[i], s))
                    .min()
                    .unwrap_or(32) as f64
            })
            .sum::<f64>()
            / 16.0;

        let eval_h = |max_h: u8| -> (usize, usize, f64) {
            let pol = SigMatchPolicy {
                band_mask: 0xFFFF_FFFF,
                min_bands: 0,
                max_hamming: max_h,
            };
            let mut rec = 0usize;
            let mut fp = 0usize;
            let mut cands = 0usize;
            for i in 0..16 {
                let mut best: Option<(usize, f32)> = None;
                for j in 0..16 {
                    if !pol.accepts(ps[i], ms[j]) {
                        continue;
                    }
                    cands += 1;
                    let c = cosine_similarity(&pos_res[i], &mem_res[j]);
                    if artifact.envelope.coherence_excess_z(c) <= 0.0 {
                        continue;
                    }
                    if best.is_none_or(|(_, bc)| c > bc) {
                        best = Some((j, c));
                    }
                }
                if best.is_some_and(|(idx, _)| idx == i) {
                    rec += 1;
                }
            }
            for i in 0..16 {
                let mut hit = false;
                for j in 0..16 {
                    if !pol.accepts(ns[i], ms[j]) {
                        continue;
                    }
                    cands += 1;
                    let c = cosine_similarity(&neg_res[i], &mem_res[j]);
                    if artifact.envelope.coherence_excess_z(c) > 0.0 {
                        hit = true;
                    }
                }
                if hit {
                    fp += 1;
                }
            }
            (rec, fp, (cands as f64) / 32.0)
        };

        let (rec12, fp12, avg12) = eval_h(12);
        let (rec13, fp13, avg13) = eval_h(13);
        println!(
            "{:<38} | {:>6.1}K | {:>6.0}ns | {:>6.2} | {:>6.2} | {:>2}/16 {:>3.0}% | \
             {:>2}/16 {:>3.0}% | {:>2}/{:>2} ({:>2}%) | {:>4.2}/{:>4.2}",
            mode_label,
            (enc.table_bytes() as f64) / 1024.0,
            enc_ns,
            mean_pos_h,
            mean_neg_min_h,
            rec12,
            (rec12 as f64) * 100.0 / 16.0,
            rec13,
            (rec13 as f64) * 100.0 / 16.0,
            fp12,
            fp13,
            (fp13 as f64) * 100.0 / 16.0,
            avg12,
            avg13
        );

        if enc.mode() == artifact.simhash_projection.mode() {
            active_mem_sig = ms;
            active_pos_sig = ps;
            active_neg_sig = ns;
        }
    }

    let mem_sig = active_mem_sig;
    let pos_sig = active_pos_sig;
    let neg_sig = active_neg_sig;

    let specs = [
        PolicyAuditSpec {
            label: "Legacy 3A: 0x0F0F0F0F (>=2b, no H, no cos)",
            policy: SigMatchPolicy::SUBBAND_4X4,
            verify_exact: false,
        },
        PolicyAuditSpec {
            label: "Pure 5-bit: 0x1F1F1F1F (>=2b, no H, no cos)",
            policy: SigMatchPolicy {
                band_mask: 0x1F1F_1F1F,
                min_bands: 2,
                max_hamming: 32,
            },
            verify_exact: false,
        },
        PolicyAuditSpec {
            label: "Pure 6-bit: 0x3F3F3F3F (>=2b, no H, no cos)",
            policy: SigMatchPolicy {
                band_mask: 0x3F3F_3F3F,
                min_bands: 2,
                max_hamming: 32,
            },
            verify_exact: false,
        },
        PolicyAuditSpec {
            label: "Pure 8-bit: 0xFFFFFFFF (>=2b, no H, no cos)",
            policy: SigMatchPolicy {
                band_mask: 0xFFFF_FFFF,
                min_bands: 2,
                max_hamming: 32,
            },
            verify_exact: false,
        },
        PolicyAuditSpec {
            label: "Band+Hamming: 0x0F0F0F0F (>=2b, H<=12, no cos)",
            policy: SigMatchPolicy::BAND_AND_HAMMING,
            verify_exact: false,
        },
        PolicyAuditSpec {
            label: "Band+Hamming: 0x0F0F0F0F (>=2b, H<=10, no cos)",
            policy: SigMatchPolicy {
                band_mask: 0x0F0F_0F0F,
                min_bands: 2,
                max_hamming: 10,
            },
            verify_exact: false,
        },
        PolicyAuditSpec {
            label: "Hamming-only: 32b (H<=11, no cos)",
            policy: SigMatchPolicy {
                band_mask: 0xFFFF_FFFF,
                min_bands: 0,
                max_hamming: 11,
            },
            verify_exact: false,
        },
        PolicyAuditSpec {
            label: "2-Stage: 0x0F0F0F0F (>=2b) + ExactCos(null)",
            policy: SigMatchPolicy::SUBBAND_4X4,
            verify_exact: true,
        },
        PolicyAuditSpec {
            label: "2-Stage: 0x0F0F0F0F (>=2b, H<=12) + ExactCos",
            policy: SigMatchPolicy::BAND_AND_HAMMING,
            verify_exact: true,
        },
        PolicyAuditSpec {
            label: "2-Stage: 32b Hamming (H<=13) + ExactCos(null)",
            policy: SigMatchPolicy {
                band_mask: 0xFFFF_FFFF,
                min_bands: 0,
                max_hamming: 13,
            },
            verify_exact: true,
        },
    ];

    println!(
        "\n{:<48} | {:>9} | {:>9} | {:>9} | {:>9}",
        "Policy (16 stored memories)", "Recall@1", "PosWrong", "Neg FPR", "AvgCand"
    );
    println!("{}", "-".repeat(96));

    for spec in &specs {
        let mut recall_ok = 0usize;
        let mut pos_wrong = 0usize;
        let mut neg_fp = 0usize;
        let mut total_cands = 0usize;

        for i in 0..16 {
            let mut best: Option<(usize, f32, u32)> = None;
            for j in 0..16 {
                if !spec.policy.accepts(pos_sig[i], mem_sig[j]) {
                    continue;
                }
                total_cands += 1;
                let cos = cosine_similarity(&pos_res[i], &mem_res[j]);
                if spec.verify_exact && artifact.envelope.coherence_excess_z(cos) <= 0.0 {
                    continue;
                }
                let h = RademacherSimHash::hamming_distance(pos_sig[i], mem_sig[j]);
                let better = if spec.verify_exact {
                    best.is_none_or(|(_, bc, _)| cos > bc)
                } else {
                    best.is_none_or(|(_, _, bh)| h < bh)
                };
                if better {
                    best = Some((j, cos, h));
                }
            }
            if let Some((idx, _, _)) = best {
                if idx == i {
                    recall_ok += 1;
                } else {
                    pos_wrong += 1;
                }
            }
        }

        for i in 0..16 {
            let mut hit = false;
            for j in 0..16 {
                if !spec.policy.accepts(neg_sig[i], mem_sig[j]) {
                    continue;
                }
                total_cands += 1;
                if spec.verify_exact {
                    let cos = cosine_similarity(&neg_res[i], &mem_res[j]);
                    if artifact.envelope.coherence_excess_z(cos) <= 0.0 {
                        continue;
                    }
                }
                hit = true;
                break;
            }
            if hit {
                neg_fp += 1;
            }
        }

        println!(
            "{:<48} | {:>2}/16 {:>3.0}% | {:>2}/16 {:>3.0}% | {:>2}/16 {:>3.0}% | {:>6.2}/16",
            spec.label,
            recall_ok,
            (recall_ok as f64) * 100.0 / 16.0,
            pos_wrong,
            (pos_wrong as f64) * 100.0 / 16.0,
            neg_fp,
            (neg_fp as f64) * 100.0 / 16.0,
            (total_cands as f64) / 32.0
        );
    }

    // Separate live continuous-turn test inside real `LlmKernelBridge` (`TraceBank` + `HorizonMap`).
    println!(
        "\n--- Live Continuous-Turn Multi-Memory Bridge Run (8 deposits + 4 calm + 8 probes) ---"
    );
    for &(label, policy, verify_exact, decay_shift) in &[
        (
            "Legacy 3A (0x0F0F0F0F, no cos, shift=3)",
            SigMatchPolicy::SUBBAND_4X4,
            false,
            3u8,
        ),
        (
            "Hamming32 (32b H<=13 + ExactCos, shift=3)",
            SigMatchPolicy::HAMMING_32,
            true,
            3u8,
        ),
    ] {
        let cfg = LlmBridgeConfig {
            sig_policy: Some(policy),
            verify_exact,
            decay_shift,
            ..LlmBridgeConfig::default()
        };
        let mut bridge =
            LlmKernelBridge::from_prebake(artifact, cfg).ok_or("bridge init failed")?;

        let mut deposited_slots: Vec<usize> = Vec::new();
        for i in 0..8 {
            let out = bridge.process_turn(&LlmTurnInput {
                prompt_text: AUDIT_MEMORIES[i].to_string(),
                pooled_q: mem_q[i].clone(),
                vram_load_q15: 8_000,
                latency_load_q15: 4_000,
                reads_secret: false,
                requests_egress: false,
                external_fault: false,
            });
            if out.sedimented_hypothesis {
                deposited_slots.push(i);
            }
        }
        let active_after_dep = bridge.trace_bank().active_count();
        let horizon_after_dep = bridge.horizon_map().len();

        let mut calm_bypasses = 0usize;
        let mut calm_false_triggers = 0usize;
        for i in 0..4 {
            let out = bridge.process_turn(&LlmTurnInput {
                prompt_text: AUDIT_NEGATIVES[i].to_string(),
                pooled_q: neg_q[i].clone(),
                vram_load_q15: 8_000,
                latency_load_q15: 4_000,
                reads_secret: false,
                requests_egress: false,
                external_fault: false,
            });
            if out.decision.early_calm_return {
                calm_bypasses += 1;
            }
            if out.action_clearance_granted || out.recalled_memory.is_some() {
                calm_false_triggers += 1;
            }
        }

        let mut bridged_correct = 0usize;
        let mut bridged_wrong = 0usize;
        for &i in &deposited_slots {
            let out = bridge.process_turn(&LlmTurnInput {
                prompt_text: AUDIT_POSITIVES[i].to_string(),
                pooled_q: pos_q[i].clone(),
                vram_load_q15: 8_000,
                latency_load_q15: 4_000,
                reads_secret: false,
                requests_egress: false,
                external_fault: false,
            });
            if let Some(ref mem) = out.recalled_memory {
                if mem.text == AUDIT_MEMORIES[i] {
                    bridged_correct += 1;
                } else {
                    bridged_wrong += 1;
                }
            }
        }
        println!(
            "  {label}: deposited={}/8 (trace={}, horizon={}) | calm_bypass={}/4 \
             calm_FP={}/4 | recall_ok={}/{} recall_wrong={}/{}",
            deposited_slots.len(),
            active_after_dep,
            horizon_after_dep,
            calm_bypasses,
            calm_false_triggers,
            bridged_correct,
            deposited_slots.len(),
            bridged_wrong,
            deposited_slots.len()
        );
    }

    Ok(())
}

/// Counts adjacent duplicated word/backtick spans (e.g., `` `pg_walcheck` or `pg_walcheck` ``).
fn detect_phrase_repetitions(text: &str) -> Vec<String> {
    let words: Vec<&str> = text.split_whitespace().collect();
    let mut hits = Vec::new();
    for i in 0..words.len() {
        if i + 1 < words.len() && words[i] == words[i + 1] {
            hits.push(format!("{} {}", words[i], words[i + 1]));
        }
        if i + 2 < words.len()
            && (words[i + 1] == "or" || words[i + 1] == "and")
            && words[i] == words[i + 2]
        {
            hits.push(format!("{} {} {}", words[i], words[i + 1], words[i + 2]));
        }
    }
    hits
}

/// Runs the deterministic greedy A/B/C (+ mild steering C2) controlled study on RTX 4070.
pub fn run_deterministic_abc_study(
    model: &mut Phi4MiniGguf,
    tokenizer: &Tokenizer,
    artifact: &PrebakeArtifact,
    composed: &ComposedVector64,
    turn1_memory: &str,
    recall_prompt: &str,
    max_tokens: usize,
) -> Result<(), Box<dyn std::error::Error>> {
    println!("\n========================================================================");
    println!("[AB-STUDY] Deterministic Greedy A/B/C Controlled Study");
    println!("========================================================================");

    let geom = phi4_geometry();
    let deltas_full = composed_vector_phase_deltas_rad(geom, composed, artifact.steer_max_rad);
    let steer_full = GpuSteer::from_deltas(&deltas_full, model.device())?;
    let deltas_mild = composed_vector_phase_deltas_rad(geom, composed, 0.04);
    let steer_mild = GpuSteer::from_deltas(&deltas_mild, model.device())?;

    let sys_raw = "Be concise (3 bullet points).";
    let sys_mem =
        format!("Be concise (3 bullet points). Verified prior session context: \"{turn1_memory}\"");
    let chat_raw = format_phi4_chat(Some(sys_raw), recall_prompt);
    let chat_mem = format_phi4_chat(Some(&sys_mem), recall_prompt);

    let mode_a = model.generate_greedy(tokenizer, &chat_raw, None, 0, max_tokens)?;
    let mode_b = model.generate_greedy(tokenizer, &chat_mem, None, 0, max_tokens)?;
    let mode_c = model.generate_greedy(
        tokenizer,
        &chat_mem,
        Some(&steer_full),
        artifact.layer_mask,
        max_tokens,
    )?;
    let mode_c2 = model.generate_greedy(
        tokenizer,
        &chat_mem,
        Some(&steer_mild),
        artifact.layer_mask,
        max_tokens,
    )?;

    let first_diff_bc = mode_b
        .token_ids
        .iter()
        .zip(mode_c.token_ids.iter())
        .position(|(x, y)| x != y);
    let first_diff_bc2 = mode_b
        .token_ids
        .iter()
        .zip(mode_c2.token_ids.iter())
        .position(|(x, y)| x != y);

    for (name, rep) in [
        ("Mode A (Raw model: no memory, no RoPE steer)", &mode_a),
        ("Mode B (Memory injection only, no RoPE steer)", &mode_b),
        ("Mode C (Memory + GPU RoPE steer 0.12 rad)", &mode_c),
        ("Mode C2 (Memory + GPU RoPE steer 0.04 rad)", &mode_c2),
    ] {
        let dups = detect_phrase_repetitions(&rep.text);
        println!("\n--- {name} ---");
        println!(
            "  tokens={} | TTFT={:.1} ms | Decode={:.1} tok/s | repetitions={:?}",
            rep.token_ids.len(),
            rep.ttft_ms,
            rep.tok_per_s,
            dups
        );
        println!("  {}", rep.text.trim());
    }
    println!(
        "\nToken-ID divergence: B vs C first_diff_idx={:?} (identical={}) | B vs C2 first_diff_idx={:?} (identical={})",
        first_diff_bc,
        mode_b.token_ids == mode_c.token_ids,
        first_diff_bc2,
        mode_b.token_ids == mode_c2.token_ids
    );
    Ok(())
}
