// name: fuzz/fuzz_targets/lmnkc_container.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

#![no_main]

use std::sync::LazyLock;

use libfuzzer_sys::fuzz_target;
use liminika_core::ContainerView;
use liminika_llm::{PrebakeArtifact, PrebakeFingerprint, RopeGeometry, RopeLayout};
use liminika_store::{
    IntegrityPolicy, SigningKeyPair, VerifyingPublicKey, verify_container_integrity,
};

static TEST_VERIFYING_KEY: LazyLock<VerifyingPublicKey> =
    LazyLock::new(|| SigningKeyPair::from_seed([0x42u8; 32]).verifying_key());

fuzz_target!(|data: &[u8]| {
    let _ = ContainerView::parse(data);
    let _ = verify_container_integrity(data, &IntegrityPolicy::AllowUnsigned);
    let _ = verify_container_integrity(data, &IntegrityPolicy::RequireContentHash);
    let _ = verify_container_integrity(
        data,
        &IntegrityPolicy::RequireSignature(*TEST_VERIFYING_KEY),
    );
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
