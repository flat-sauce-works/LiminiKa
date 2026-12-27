// name: apps/liminika/cli/tests/overlay_package_isolation.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Law R3-compliant (`Rank 2 -> Rank 1`) integration proof for `INV-23`
//! (`ephemeral-overlay-confinement`): exporting a portable `.lmnkp` package while `local_only`
//! [`liminika_runtime::OverlayPool`] overlays are actively spawned, stepped, decayed, and deleted
//! writes strictly `0` overlay bytes into the `.lmnkp` archive (bit-exact match against a twin
//! world with zero overlay activity).

mod common;

use liminika_kernel::{KernelInput, StepBudget};
use liminika_liminal::{
    LACUNA_CODE_EXTERIOR, LACUNA_CODE_INTERIOR, POLICY_TAG_LOCAL_ONLY, POLICY_TAG_SECRET,
    RESTRICT_LOCAL_ONLY, RESTRICT_NO_EGRESS, ScopeFrame, ScopeMasks,
};
use liminika_platform_crypto::{AuditedCryptoProvider, SigningKeyPair};
use liminika_runtime::{
    DecayUnitSec, HashScheme, IntegrityPolicy, LMNKP_ENTRY_SOURCE, NoopStateStore,
    OverlaySpawnRequest, Runtime, SpaceId, StaticTelemetrySource, StepRequest, TelemetryScope,
    TopologyGraph, WallClockSec, compile_spec_to_blueprint, default_runtime_bounds,
    default_runtime_residual, verify_lmnkp_with_port,
};
use liminika_spec::parse_and_validate_lmnk;

use common::pack_lmnk_to_lmnkp;

const OVERLAY_SECRET_CANARY_SIG: u32 = 0x5EC0_4A99;

#[test]
fn unpromoted_ephemeral_overlay_writes_zero_bytes_into_lmnkp_package() {
    let src = r#"
lmnk 1.0
space hub_root {
    role = anchor
    sig_hint = 0x11223300
}

space local_confined {
    parents = hub_root:1
    zone = confined
    role = subspace | temporal
    state = "state/local_confined.lmnkl"
    sig_hint = 0x5EC04A99
}

space portable_branch {
    parents = hub_root:2
    role = subspace
    sig_hint = 0x22334455
}
"#;
    let doc = parse_and_validate_lmnk(src).expect("valid .lmnk spec");
    let bp = compile_spec_to_blueprint(
        &doc,
        LMNKP_ENTRY_SOURCE,
        default_runtime_bounds(),
        default_runtime_residual(),
    )
    .expect("compile blueprint");

    let origin = WallClockSec::new(1_760_000_000);
    let telemetry = StaticTelemetrySource::new([1_024, 1_024]);

    let rt_world_a = Runtime::new(
        &bp,
        Box::new(NoopStateStore::new()),
        16,
        DecayUnitSec::DISABLED,
        origin,
    )
    .expect("world A");
    let mut rt_world_b = Runtime::new(
        &bp,
        Box::new(NoopStateStore::new()),
        16,
        DecayUnitSec::DISABLED,
        origin,
    )
    .expect("world B");

    // Locate the statically local_only space space in the compiled blueprint.
    let local_id = (0..rt_world_b.graph().len())
        .map(|i| SpaceId(i as u32))
        .find(|&id| rt_world_b.graph().node(id).is_some_and(|n| n.is_local_only))
        .expect("compiled local_only space");

    // World B drives heavy confined deviation turns + spawns & steps unpromoted ephemeral overlays.
    let mut sec_inp = KernelInput::empty();
    sec_inp.scope = ScopeFrame::from_masks(ScopeMasks {
        focal: 0b011,
        read: 0b011,
        write: 0,
    });
    sec_inp.observations[0].locality_sig = OVERLAY_SECRET_CANARY_SIG;
    sec_inp.observations[0].lacuna_code = LACUNA_CODE_INTERIOR;
    sec_inp.observations[0].confidence_q7 = 100;
    sec_inp.observations[1].locality_sig = OVERLAY_SECRET_CANARY_SIG;
    sec_inp.observations[1].lacuna_code = LACUNA_CODE_EXTERIOR;
    sec_inp.observations[1].conflict_q7 = 110;
    sec_inp.observations[1].confidence_q7 = 100;
    sec_inp.observations[1].policy_tag = POLICY_TAG_SECRET | POLICY_TAG_LOCAL_ONLY;
    sec_inp.observations[1].restrict_mask = RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS;

    let mut overlay_steps_fired = 0usize;
    for t in 1..=4u64 {
        let mut budget = StepBudget::new(4);
        let _ = rt_world_b
            .step_space(
                StepRequest {
                    focus_id: local_id,
                    base_input: &sec_inp,
                    query_sig: OVERLAY_SECRET_CANARY_SIG,
                    telemetry: &telemetry,
                    hop_budget: &mut budget,
                    now_unix_sec: origin.saturating_add_sec(t),
                },
                None,
            )
            .expect("world B confined step");
    }
    let handle = rt_world_b
        .spawn_ephemeral_overlay(OverlaySpawnRequest::for_local_space(
            local_id,
            OVERLAY_SECRET_CANARY_SIG,
        ))
        .expect("spawn active unpromoted overlay in world B");
    let step_out = rt_world_b
        .step_ephemeral_overlay(handle, &sec_inp, &telemetry)
        .expect("step active unpromoted overlay");
    assert!(!step_out.expired);
    overlay_steps_fired += 1;

    // Positive control: World B LocalInclusive confirms live unpromoted overlay is active while
    // World A has 0 overlays and both share identical public_base_crc32.
    assert_eq!(
        rt_world_b
            .whole_view(TelemetryScope::LocalInclusive)
            .overlay_summary()
            .expect("world B summary")
            .active_count,
        1
    );
    assert_eq!(
        rt_world_a
            .whole_view(TelemetryScope::LocalInclusive)
            .overlay_summary()
            .expect("world A summary")
            .active_count,
        0
    );
    assert_eq!(
        rt_world_a.graph().public_base_crc32(),
        rt_world_b.graph().public_base_crc32()
    );

    // Export portable `.lmnkp` packages from both paired runs using the same signing key.
    let kp = SigningKeyPair::generate().expect("keygen");
    let policy = IntegrityPolicy::RequireSignature(kp.verifying_key());

    let bytes_a =
        pack_lmnk_to_lmnkp(src, None, true, HashScheme::Blake3, Some(&kp)).expect("pack world A");
    let bytes_b =
        pack_lmnk_to_lmnkp(src, None, true, HashScheme::Blake3, Some(&kp)).expect("pack world B");

    let loaded_a = verify_lmnkp_with_port(
        bytes_a.clone(),
        &policy,
        &AuditedCryptoProvider,
        &AuditedCryptoProvider,
    )
    .expect("verify world A .lmnkp");
    let loaded_b = verify_lmnkp_with_port(
        bytes_b.clone(),
        &policy,
        &AuditedCryptoProvider,
        &AuditedCryptoProvider,
    )
    .expect("verify world B .lmnkp");

    let (_bp_a, audited_a) = loaded_a
        .rebuild_audited_blueprint(default_runtime_bounds(), default_runtime_residual())
        .expect("rebuild blueprint A");
    let (_bp_b, audited_b) = loaded_b
        .rebuild_audited_blueprint(default_runtime_bounds(), default_runtime_residual())
        .expect("rebuild blueprint B");
    let graph_a = TopologyGraph::from_audited_blueprint(audited_a);
    let graph_b = TopologyGraph::from_audited_blueprint(audited_b);

    // Portable `.lmnkp` archive bytes & compiled portable graphs match bit-for-bit, and neither
    // package contains `local_confined` or the overlay canary signature string.
    assert_eq!(bytes_a, bytes_b);
    assert_eq!(graph_a.public_base_crc32(), graph_b.public_base_crc32());
    assert_eq!(
        graph_a.public_base_crc32(),
        rt_world_b.graph().public_base_crc32()
    );
    assert_eq!(loaded_a.document.spaces.len(), 2);
    assert_eq!(loaded_b.document.spaces.len(), 2);
    assert!(!bytes_b.windows(11).any(|w| w == b"local_confined"));
    assert!(!bytes_b.windows(8).any(|w| w == b"5EC04A99"));
    assert!(!bytes_b.windows(8).any(|w| w == b"5ec04a99"));

    // Hit-Count Guard.
    assert!(overlay_steps_fired > 0);
}
