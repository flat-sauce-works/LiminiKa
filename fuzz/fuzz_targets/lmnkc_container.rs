// name: fuzz/fuzz_targets/lmnkc_container.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

#![no_main]

use libfuzzer_sys::fuzz_target;
use liminika_adapter::llm::{PrebakeArtifact, PrebakeFingerprint, RopeGeometry, RopeLayout};
use liminika_core::ContainerView;
use liminika_host::{IntegrityPolicy, verify_container_integrity};

fuzz_target!(|data: &[u8]| {
    let _ = ContainerView::parse(data);
    let _ = verify_container_integrity(data, &IntegrityPolicy::AllowUnsigned);
    let _ = verify_container_integrity(data, &IntegrityPolicy::RequireContentHash);
    let geom = RopeGeometry {
        layout: RopeLayout::HalfSplit,
        head_dim: 32,
        rotary_dim: 32,
        num_q_heads: 2,
        num_kv_heads: 2,
        num_layers: 4,
    };
    let fp = PrebakeFingerprint::new(0x4C4D_4E4B_4655_5A5A, &["probe"], geom);
    let _ = PrebakeArtifact::decode(data, &fp);
});
