// name: adapters/llm/tests/common/mod.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Shared deterministic calibration and broker helpers for `liminika-llm` runtime integration tests.

use liminika_liminal::LogicalEpoch;
use liminika_llm::{
    CalibrationConfig, CalibrationFingerprint, CalibrationProfile, LlmBrokerClient, RopeGeometry,
    RopeLayout, calibrate_from_probes,
};
use liminika_projection::{SigMatchPolicy, SimHashMode};
use liminika_runtime::{
    AxisId, AxisReading, BrokerDecision, BrokerPolicy, HoldTicks, ObserverIndex, ResourceBroker,
};

pub fn rope_geom(
    head_dim: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    layers: usize,
) -> RopeGeometry {
    let g = RopeGeometry {
        layout: RopeLayout::HalfSplit,
        head_dim,
        rotary_dim: head_dim,
        num_q_heads,
        num_kv_heads,
        num_layers: layers,
    };
    g.validate().expect("valid geometry");
    g
}

pub fn make_probes(prefix: &str, count: usize) -> Vec<String> {
    (0..count).map(|i| format!("{prefix} {i}")).collect()
}

pub fn calibrate_space_profile(
    model_hash: u64,
    geom: RopeGeometry,
    probe_texts: &[&str],
    space_seed: u64,
) -> CalibrationProfile {
    let dim = geom.q_rot_len();
    let per_layer: Vec<Vec<Vec<f32>>> = (0..4usize)
        .map(|layer| {
            (0..12usize)
                .map(|probe| {
                    let mut st = space_seed
                        ^ ((layer as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15))
                        ^ ((probe as u64 + 1).wrapping_mul(0xBF58_476D_1CE4_E5B9));
                    (0..dim)
                        .map(|d| {
                            st = st.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                            let unit = (((st >> 40) as f32) / ((1u32 << 24) as f32)) * 2.0 - 1.0;
                            let bias = if d % 4 == ((space_seed as usize) % 4) {
                                0.35
                            } else {
                                0.0
                            };
                            unit + bias
                        })
                        .collect()
                })
                .collect()
        })
        .collect();
    let fp = CalibrationFingerprint::new(model_hash, [0u8; 32], probe_texts, geom);
    let cfg = CalibrationConfig {
        cka_target_layers: 2,
        prior_rank: 2,
        steer_max_rad: 0.25,
        sig_policy: SigMatchPolicy::HAMMING_32,
        simhash_mode: SimHashMode::AlignedRademacher,
    };
    calibrate_from_probes(&per_layer, probe_texts, fp, geom, cfg).expect("synthetic calibration")
}

pub fn setup_profile(
    model_hash: u64,
    prefix: &str,
    count: usize,
    seed: u64,
) -> (RopeGeometry, CalibrationFingerprint, CalibrationProfile) {
    let geom = rope_geom(32, 2, 2, 4);
    let probes = make_probes(prefix, count);
    let refs: Vec<&str> = probes.iter().map(String::as_str).collect();
    let fp = CalibrationFingerprint::new(model_hash, [0u8; 32], &refs, geom);
    let art = calibrate_space_profile(model_hash, geom, &refs, seed);
    (geom, fp, art)
}

pub fn broker_policy(enter: u8, exit: u8, evict: u32, suspend: u32, restore: u32) -> BrokerPolicy {
    BrokerPolicy {
        pressure_enter_headroom_q7: enter,
        pressure_exit_headroom_q7: exit,
        evict_hold: HoldTicks::new(evict),
        suspend_hold: HoldTicks::new(suspend),
        restore_hold: HoldTicks::new(restore),
    }
}

pub fn btick(
    broker: &mut ResourceBroker,
    axis: AxisId,
    headroom: u8,
    doms: &mut [LlmBrokerClient<'_>],
    obs: &ObserverIndex,
    epoch: u32,
) -> BrokerDecision {
    broker.arbitrate_tick(
        &[AxisReading::new(axis, headroom, false)],
        doms,
        obs,
        LogicalEpoch::new(epoch),
    )
}
