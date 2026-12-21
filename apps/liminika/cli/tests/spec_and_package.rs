// name: apps/liminika/cli/tests/spec_and_package.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Integration proofs for structure-only `.lmnk` spec (`liminika-spec`), `spec_compiler`,
//! `.lmnkp` triple hard-reject packer/verifier, BLAKE3 + Ed25519 integrity, and
//! validation of all `examples/spec/*.lmnk` blueprints.

mod common;

use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use liminika_core::{
    CONTAINER_FLAG_LOCAL, CONTAINER_FLAG_PORTABLE_PACKAGE, CONTAINER_FLAG_SNAPSHOT,
    CONTAINER_PROFILE_STATE, SECTION_KIND_TRACE_BANK, SectionInput,
};
use liminika_kernel::{
    LANE_FLAG_BYPASS_OK, LaneSpec, PORT_ROLE_ANCHOR, PORT_ROLE_SUBSPACE, PORT_ROLE_TEMPORAL,
    PortSpec, SpaceTopology, TOPOLOGY_FLAG_ALLOW_BYPASS,
};
use liminika_liminal::{POLICY_TAG_PINNED_GUARD, PolicyTag, RESTRICT_PINNED, TagClause};
use liminika_platform_crypto::{
    AuditedCryptoProvider, SigningKeyPair, compute_digest_bytes, verify_lmnkp,
};
use liminika_runtime::{
    GraphBlueprint, GraphError, HashAlgorithm, IntegrityError, IntegrityPolicy,
    IntegrityTrustLevel, LMNKP_ENTRY_SOURCE, LmnkPackageBuilder, LmnkPackageError,
    LmnkPackageOwned, PageLocator, SpaceBlueprint, TopologyGraph, WallClockSec,
    compile_lmnk_source_to_graph, compile_spec_to_blueprint, default_runtime_bounds,
    default_runtime_residual, digest_to_hex, pack_lmnk_bytes_to_lmnkp_with_port,
    verify_archive_entries_integrity_with_port, verify_container_integrity_with_port,
};
use liminika_spec::{SpecErrorKind, parse_and_validate_lmnk};

use common::{TestSealedStore, load_lmnkp_from_path, pack_lmnk_to_lmnkp, seal_container_sections};

fn unique_temp_dir(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "liminika_store_pkg_{label}_{}_{nanos}",
        std::process::id()
    ));
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

#[test]
fn test_lmnkp_detach_local_preserves_public_base_crc32_and_seals_immutable_resources() {
    let dir = unique_temp_dir("detach_and_resources");
    let assets_dir = dir.join("assets");
    fs::create_dir_all(&assets_dir).expect("create assets dir");

    let anchor_payload = b"immutable-anchor-table-v1-blake3-bytes";
    let blake_payload = b"immutable-projection-table-v1-blake3-bytes";
    fs::write(assets_dir.join("anchor_tbl.bin"), anchor_payload).expect("write anchor asset");
    fs::write(assets_dir.join("proj_blake.bin"), blake_payload).expect("write blake asset");

    let anchor_hex = digest_to_hex(&compute_digest_bytes(HashAlgorithm::Blake3, anchor_payload));
    let blake_hex = digest_to_hex(&compute_digest_bytes(HashAlgorithm::Blake3, blake_payload));

    // Deliberately place the `local_only` sibling BEFORE the portable sibling so index shifting
    // would break `public_base_crc32` if public digests depended on raw mixed SpaceId numbers.
    let src = format!(
        r#"
lmnk 1.0

resource anchor_tbl {{
    path = "assets/anchor_tbl.bin"
    blake3 = "{anchor_hex}"
}}

resource proj_tbl {{
    path = "assets/proj_blake.bin"
    blake3 = "{blake_hex}"
}}

space hub_root {{
    role = anchor
    state = "state/hub_root.lmnkl"
    cadence = 1h
    uses = anchor_tbl
}}

space private_before_portable {{
    parents = hub_root:1
    zone = confined
    role = subspace | temporal
    state = "state/private.lmnkl"
    sig_hint = 0xDEADBEEF
}}

space portable_branch {{
    parents = hub_root:2
    role = subspace
    sig_hint = 0x11223344
    cadence = 10m
    uses = proj_tbl
}}
"#
    );

    let (_doc_full, _bp_full, graph_full) = compile_lmnk_source_to_graph(
        &src,
        LMNKP_ENTRY_SOURCE,
        default_runtime_bounds(),
        default_runtime_residual(),
    )
    .expect("compile full graph");
    assert_eq!(graph_full.len(), 3);

    let kp = SigningKeyPair::generate().expect("keygen");
    let wrong_kp = SigningKeyPair::generate().expect("wrong keygen");

    // 1. Packing with `detach_local = false` must hard-reject local contamination.
    assert_eq!(
        pack_lmnk_to_lmnkp(&src, Some(&dir), false, HashAlgorithm::Blake3, Some(&kp)),
        Err(LmnkPackageError::LocalContamination)
    );

    // 2. Packing with `detach_local = true` succeeds for BLAKE3 + Ed25519.
    let algo = HashAlgorithm::Blake3;
    {
        let pkg_bytes = pack_lmnk_to_lmnkp(&src, Some(&dir), true, algo, Some(&kp))
            .expect("pack detached .lmnkp");

        let policy = IntegrityPolicy::RequireSignature(kp.verifying_key());
        let verified = verify_lmnkp(pkg_bytes.clone(), &policy).expect("verify .lmnkp");
        assert_eq!(verified.integrity.algorithm, algo);
        assert_eq!(
            verified.integrity.trust_level,
            IntegrityTrustLevel::SignatureVerified
        );

        // Wrong Ed25519 verifying key MUST fail closed.
        let wrong_policy = IntegrityPolicy::RequireSignature(wrong_kp.verifying_key());
        assert!(matches!(
            verify_lmnkp(pkg_bytes.clone(), &wrong_policy),
            Err(LmnkPackageError::Integrity(
                IntegrityError::SignatureVerificationFailed
            ))
        ));

        // Rebuilt portable Graph must match original full Graph `public_base_crc32()` bit-for-bit.
        let (_bp_portable, audited_portable) = verified
            .rebuild_audited_blueprint(default_runtime_bounds(), default_runtime_residual())
            .expect("rebuild portable blueprint");
        let graph_portable = TopologyGraph::from_audited_blueprint(audited_portable);
        assert_eq!(graph_portable.len(), 2);
        assert_eq!(
            graph_portable.public_base_crc32(),
            graph_full.public_base_crc32(),
            "public_base_crc32 must stay bit-for-bit invariant across --detach-local"
        );
        assert_ne!(
            graph_portable.map_crc32(liminika_runtime::TelemetryScope::LocalInclusive),
            graph_full.map_crc32(liminika_runtime::TelemetryScope::LocalInclusive),
            "full map_crc32 must reflect detached local overlay"
        );

        // Raw 64B-aligned immutable resource payloads match byte-for-byte (no nested LMNK wrap).
        let got_anchor = verified
            .extract_resource("anchor_tbl")
            .expect("extract anchor_tbl");
        let got_blake = verified
            .extract_resource("proj_tbl")
            .expect("extract proj_tbl");
        assert_eq!(got_anchor, anchor_payload);
        assert_eq!(got_blake, blake_payload);

        // 1-bit tamper in the middle of the .lmnkp archive MUST fail closed.
        let mut tampered = pkg_bytes.clone();
        let mid = tampered.len() / 2;
        tampered[mid] ^= 0x01;
        assert!(verify_lmnkp(tampered, &policy).is_err());

        // Trailing polyglot bytes appended after EOCD MUST fail closed.
        let mut polyglot = pkg_bytes;
        polyglot.extend_from_slice(b"POLYGLOT");
        assert!(matches!(
            verify_lmnkp(polyglot, &policy),
            Err(LmnkPackageError::MalformedArchive)
        ));
    }

    // 3. Mismatched immutable resource digest fails closed during pack.
    fs::write(assets_dir.join("anchor_tbl.bin"), b"corrupted-asset-bytes").expect("corrupt asset");
    assert_eq!(
        pack_lmnk_to_lmnkp(&src, Some(&dir), true, HashAlgorithm::Blake3, Some(&kp)),
        Err(LmnkPackageError::ResourceDigestMismatch)
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_portable_under_local_parent_rejected_at_spec_and_graph_layers() {
    // 1. Spec layer rejects portable child declared under a confined parent.
    let bad_spec = r#"
lmnk 1.0
space local_parent {
    zone = confined
}

space portable_child {
    parents = local_parent:1
}
"#;
    let err = parse_and_validate_lmnk(bad_spec).unwrap_err();
    assert_eq!(err.kind, SpecErrorKind::PortableUnderLocalParent);

    // 2. Programmatic TopologyGraph layer also rejects portable child under local_only parent.
    let mut topo = SpaceTopology::empty();
    topo.flags = TOPOLOGY_FLAG_ALLOW_BYPASS;
    topo.port_count = 2;
    topo.ports[0] = PortSpec::new(
        PolicyTag::new(POLICY_TAG_PINNED_GUARD),
        RESTRICT_PINNED,
        PORT_ROLE_ANCHOR,
    );
    topo.ports[1] = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_TEMPORAL);
    topo.recompute_masks();
    topo.lane_count = 1;
    topo.lanes[0] = LaneSpec::new(0b11, 0b01, 64, LANE_FLAG_BYPASS_OK);
    topo.tag_clauses[0] = TagClause::TAINTED_EGRESS_TRIAD;

    let bp = GraphBlueprint {
        spaces: vec![
            SpaceBlueprint {
                name: "local_p".to_string(),
                parents: Vec::new(),
                required_parent_mask: 0,
                role_flags: PORT_ROLE_ANCHOR,
                temporal_kind: liminika_liminal::TemporalKind::Temporal,
                is_local_only: true,
                locality_sig_hint: 0,
                space_tag: 0,
                topology: topo,
                bound_specs: default_runtime_bounds(),
                residual: default_runtime_residual(),
                page_locator: PageLocator {
                    blueprint_rel: "local.lmnk".to_string(),
                    state_rel: None,
                },
                executor_slot: None,
                absence_mode: None,
                root_domain: None,
            },
            SpaceBlueprint {
                name: "portable_c".to_string(),
                parents: vec![liminika_runtime::ParentBinding { parent: 0, port: 1 }],
                required_parent_mask: 0,
                role_flags: PORT_ROLE_SUBSPACE,
                temporal_kind: liminika_liminal::TemporalKind::Temporal,
                is_local_only: false,
                locality_sig_hint: 0,
                space_tag: 0,
                topology: topo,
                bound_specs: default_runtime_bounds(),
                residual: default_runtime_residual(),
                page_locator: PageLocator {
                    blueprint_rel: "portable.lmnk".to_string(),
                    state_rel: None,
                },
                executor_slot: None,
                absence_mode: None,
                root_domain: None,
            },
        ],
        cross_links: Vec::new(),
    };
    assert_eq!(
        TopologyGraph::from_blueprint(&bp).unwrap_err(),
        GraphError::PortableUnderLocalParent {
            space_index: 1,
            parent_index: 0,
        }
    );
}

#[test]
fn test_lmnkp_three_stage_hard_reject_and_path_guard() {
    let mut builder = LmnkPackageBuilder::new();

    // Stage 1: `.lmnkl` extension hard-rejected (case-insensitive).
    assert!(matches!(
        builder.add_entry("state/private.LMNKL", b"anything".to_vec(), false),
        Err(LmnkPackageError::LocalContamination)
    ));

    // Stage 2: `LMNK` container carrying `CONTAINER_FLAG_LOCAL` disguised as `.bin` hard-rejected.
    let sec = SectionInput {
        kind: SECTION_KIND_TRACE_BANK,
        flags: 0,
        payload: b"local-trace-payload",
    };
    let local_container = seal_container_sections(
        CONTAINER_PROFILE_STATE,
        CONTAINER_FLAG_SNAPSHOT | CONTAINER_FLAG_LOCAL,
        0x1122_3344,
        WallClockSec::ZERO,
        &[sec],
        None,
    )
    .expect("seal local container");
    assert!(matches!(
        builder.add_entry("assets/disguised.bin", local_container, true),
        Err(LmnkPackageError::LocalContamination)
    ));

    // Stage 3a: `.lmnk 1.0` entry carrying `zone = confined` hard-rejected.
    let local_spec = b"lmnk 1.0\nspace s { zone = confined }\n".to_vec();
    assert!(matches!(
        builder.add_entry("source.lmnk", local_spec, false),
        Err(LmnkPackageError::LocalContamination)
    ));

    // Stage 3b: `.lmnk 1.0` entry carrying `restrict = ephemeral` hard-rejected.
    let ephemeral_spec = b"lmnk 1.0\nspace s { restrict = ephemeral }\n".to_vec();
    assert!(matches!(
        builder.add_entry("source.lmnk", ephemeral_spec, false),
        Err(LmnkPackageError::EphemeralPersistenceDenied)
    ));

    // Path traversal & Win32 reserved device names hard-rejected.
    assert!(matches!(
        builder.add_entry("../escape.txt", b"x".to_vec(), false),
        Err(LmnkPackageError::InvalidEntryName(_))
    ));
    assert!(matches!(
        builder.add_entry("assets/CON.bin", b"x".to_vec(), false),
        Err(LmnkPackageError::InvalidEntryName(_))
    ));
    assert!(matches!(
        builder.add_entry("assets\\backslash.bin", b"x".to_vec(), false),
        Err(LmnkPackageError::InvalidEntryName(_))
    ));

    // Load-side disk roundtrip through `LmnkPackageOwned::load_from_path` (bounded Read::take).
    let dir = unique_temp_dir("load_path");
    let pkg_path = dir.join("valid.lmnkp");
    let kp = SigningKeyPair::generate().expect("keygen");
    let clean_spec = "lmnk 1.0\nspace root { role = anchor }\n";
    let pkg_bytes = pack_lmnk_to_lmnkp(clean_spec, None, false, HashAlgorithm::Blake3, Some(&kp))
        .expect("pack clean");
    fs::write(&pkg_path, &pkg_bytes).expect("write pkg");
    let loaded = load_lmnkp_from_path(&pkg_path).expect("load from path");
    let rep = loaded
        .verify_integrity_with_port(
            &IntegrityPolicy::RequireSignature(kp.verifying_key()),
            &AuditedCryptoProvider,
            &AuditedCryptoProvider,
        )
        .expect("verify loaded");
    assert_eq!(rep.algorithm, HashAlgorithm::Blake3);
    assert_eq!(rep.trust_level, IntegrityTrustLevel::SignatureVerified);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_all_examples_spec_files_parse_compile_pack_and_verify() {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let examples_dir = manifest_dir
        .parent()
        .and_then(Path::parent)
        .and_then(Path::parent)
        .expect("workspace root")
        .join("examples")
        .join("spec");

    let mut lmnk_files: Vec<PathBuf> = fs::read_dir(&examples_dir)
        .expect("read examples/spec")
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("lmnk"))
        .collect();
    lmnk_files.sort();
    assert!(
        lmnk_files.len() >= 3,
        "expected >= 3 examples/spec/*.lmnk files, found {}",
        lmnk_files.len()
    );

    let kp = SigningKeyPair::generate().expect("keygen");
    let policy = IntegrityPolicy::RequireSignature(kp.verifying_key());

    for path in lmnk_files {
        let src = fs::read_to_string(&path).expect("read example .lmnk");
        assert!(
            !src.contains('\r'),
            "example {} must use pure LF",
            path.display()
        );
        let (_doc, _bp, graph_full) = compile_lmnk_source_to_graph(
            &src,
            LMNKP_ENTRY_SOURCE,
            default_runtime_bounds(),
            default_runtime_residual(),
        )
        .unwrap_or_else(|e| panic!("failed to compile {}: {e}", path.display()));

        let pkg = pack_lmnk_to_lmnkp(&src, None, true, HashAlgorithm::Blake3, Some(&kp))
            .unwrap_or_else(|e| panic!("failed to pack {}: {e}", path.display()));
        let verified = verify_lmnkp(pkg, &policy)
            .unwrap_or_else(|e| panic!("failed to verify {}: {e}", path.display()));
        let (_bp_p, audited_p) = verified
            .rebuild_audited_blueprint(default_runtime_bounds(), default_runtime_residual())
            .expect("rebuild example blueprint");
        let graph_p = TopologyGraph::from_audited_blueprint(audited_p);
        assert_eq!(
            graph_p.public_base_crc32(),
            graph_full.public_base_crc32(),
            "public_base_crc32 mismatch on {}",
            path.display()
        );
    }
}

#[test]
fn lmnkp_stage2_rejects_portable_container_with_smuggled_trailing_bytes() {
    let portable_container = seal_container_sections(
        CONTAINER_PROFILE_STATE,
        CONTAINER_FLAG_PORTABLE_PACKAGE,
        0x1122_3344,
        WallClockSec::ZERO,
        &[SectionInput {
            kind: SECTION_KIND_TRACE_BANK,
            flags: 0,
            payload: b"portable-asset",
        }],
        None,
    )
    .expect("seal portable container");
    let local_container = seal_container_sections(
        CONTAINER_PROFILE_STATE,
        CONTAINER_FLAG_LOCAL | CONTAINER_FLAG_SNAPSHOT,
        0x1122_3344,
        WallClockSec::ZERO,
        &[SectionInput {
            kind: 0x0001,
            flags: 0,
            payload: b"smuggled-local-state",
        }],
        None,
    )
    .expect("seal local container");

    let mut smuggled = portable_container;
    smuggled.extend_from_slice(&local_container);

    let mut builder = LmnkPackageBuilder::new();
    builder
        .add_source_lmnk(b"lmnk 1.0\nspace root {}\n".to_vec())
        .unwrap();
    let err = builder
        .add_entry("resources/smuggled.bin", smuggled, true)
        .unwrap_err();
    assert_eq!(
        err,
        LmnkPackageError::MalformedArchive,
        "expected Stage 2 to reject smuggled trailing bytes, got {err:?}"
    );
}

#[test]
fn lmnkp_builder_enforces_cumulative_byte_limit_without_polluting_builder_state() {
    let mut builder = LmnkPackageBuilder::new();
    builder
        .add_entry("a.bin", vec![0x11u8; 40 * 1024 * 1024], false)
        .expect("40 MiB entry fits under 64 MiB limit");

    // Adding a second 30 MiB entry exceeds 64 MiB cumulatively and must fail closed without
    // polluting `seen_names` or `entries`.
    let err = builder
        .add_entry("b.bin", vec![0x22u8; 30 * 1024 * 1024], false)
        .unwrap_err();
    assert_eq!(
        err,
        LmnkPackageError::LimitExceeded,
        "expected cumulative LimitExceeded, got {err:?}"
    );

    // Reusing the same name `b.bin` with a small payload succeeds, proving builder state stayed
    // unpolluted after the rejected call.
    builder
        .add_entry("b.bin", vec![0x33u8; 128], false)
        .expect("builder state must remain unpolluted after LimitExceeded");
    let raw = builder.build().expect("build within 64 MiB");
    let pkg = LmnkPackageOwned::from_bytes(raw).expect("parse built package");
    assert_eq!(pkg.entries().len(), 2);
    assert_eq!(pkg.entry_bytes("b.bin").expect("b.bin").len(), 128);
}

#[test]
fn lmnkp_parser_rejects_disallowed_zip_flags_and_cd_lfh_flag_mismatch() {
    let mut builder = LmnkPackageBuilder::new();
    builder
        .add_entry("notes.txt", b"hello".to_vec(), false)
        .expect("add entry");
    let baseline = builder.build().expect("build baseline");
    assert!(LmnkPackageOwned::from_bytes(baseline.clone()).is_ok());

    let cd_sig = 0x0201_4B50u32.to_le_bytes();
    let cd_pos = baseline
        .windows(4)
        .position(|w| w == cd_sig)
        .expect("locate CD header");

    // Every disallowed general-purpose bit flag must be rejected fail-closed.
    for bad_bit in [
        0x0001u16, 0x0002, 0x0008, 0x0020, 0x0040, 0x2000, 0x4000, 0x8000,
    ] {
        let mut mutated = baseline.clone();
        let flags = 0x0800u16 | bad_bit;
        mutated[6..8].copy_from_slice(&flags.to_le_bytes());
        mutated[cd_pos + 8..cd_pos + 10].copy_from_slice(&flags.to_le_bytes());
        let err = LmnkPackageOwned::from_bytes(mutated).unwrap_err();
        assert_eq!(
            err,
            LmnkPackageError::UnsupportedFeature,
            "expected UnsupportedFeature for flag bit 0x{bad_bit:04x}, got {err:?}"
        );
    }

    // LFH/CD mismatch between valid UTF-8 flag (0x0800) and cleared flag (0x0000) is rejected.
    let mut mismatch = baseline.clone();
    mismatch[6..8].copy_from_slice(&0x0000u16.to_le_bytes());
    let err = LmnkPackageOwned::from_bytes(mismatch).unwrap_err();
    assert_eq!(
        err,
        LmnkPackageError::HeaderMismatch,
        "expected HeaderMismatch on LFH/CD flag disagreement, got {err:?}"
    );

    // Clearing the canonical UTF-8 flag (0x0000) in both LFH and CD is rejected fail-closed.
    let mut cleared = baseline;
    cleared[6..8].copy_from_slice(&0x0000u16.to_le_bytes());
    cleared[cd_pos + 8..cd_pos + 10].copy_from_slice(&0x0000u16.to_le_bytes());
    let err = LmnkPackageOwned::from_bytes(cleared).unwrap_err();
    assert_eq!(
        err,
        LmnkPackageError::UnsupportedFeature,
        "expected UnsupportedFeature when canonical UTF-8 flag is cleared, got {err:?}"
    );

    // Non-ASCII NFD/NFC entry names are rejected fail-closed at pack time (macOS APFS parity).
    let mut non_ascii_builder = LmnkPackageBuilder::new();
    for bad in ["cafe\u{0301}.txt", "caf\u{00E9}.txt"] {
        assert!(matches!(
            non_ascii_builder.add_entry(bad, b"blocked".to_vec(), false),
            Err(LmnkPackageError::InvalidEntryName(_))
        ));
    }
}

#[test]
fn lmnkp_3os_deterministic_reference_blake3_and_privacy_invariants() {
    use liminika_platform_crypto::AuditedCryptoProvider;
    use liminika_runtime::StateSealCipher;

    let spec = concat!(
        "lmnk 1.0\n",
        "space root {\n",
        "    role = anchor\n",
        "}\n",
        "space leaf {\n",
        "    parents = root\n",
        "    role = temporal\n",
        "}\n",
    );

    let pkg_blake3 = pack_lmnk_bytes_to_lmnkp_with_port(
        spec,
        &[],
        false,
        HashAlgorithm::Blake3,
        &AuditedCryptoProvider,
        None,
    )
    .expect("deterministic blake3 pack");

    // Re-packing must be 100% byte-identical and independent of wall clock or host OS.
    assert_eq!(
        pkg_blake3,
        pack_lmnk_bytes_to_lmnkp_with_port(
            spec,
            &[],
            false,
            HashAlgorithm::Blake3,
            &AuditedCryptoProvider,
            None,
        )
        .expect("second blake3 pack")
    );

    // Verify Option A-1 canonical sorted order, 1980-01-01 DOS date (0x0021), 00:00:00 time
    // (0x0000), OS-independent version_made_by (20), and zero file attributes/comments.
    let owned_b3 = LmnkPackageOwned::from_bytes(pkg_blake3.clone()).expect("parse b3");
    let names_b3: Vec<&str> = owned_b3.entries().iter().map(|e| e.name.as_str()).collect();
    assert_eq!(names_b3, vec!["integrity.lmnkhash", "source.lmnk"]);
    // First LFH at offset 0: DOS time 00:00:00 (0x0000), DOS date 1980-01-01 (0x0021).
    assert_eq!(&pkg_blake3[10..12], &0x0000u16.to_le_bytes());
    assert_eq!(&pkg_blake3[12..14], &0x0021u16.to_le_bytes());
    // EOCD at tail: comment length 0.
    let eocd = pkg_blake3.len() - 22;
    assert_eq!(&pkg_blake3[eocd..eocd + 4], &0x0605_4B50u32.to_le_bytes());
    assert_eq!(&pkg_blake3[eocd + 20..eocd + 22], &0u16.to_le_bytes());

    let crypto = AuditedCryptoProvider;
    let b3_hex = digest_to_hex(&crypto.digest(HashAlgorithm::Blake3, &pkg_blake3));
    assert_eq!(
        (pkg_blake3.len(), b3_hex.as_str()),
        (
            371,
            "ae1288a4de8ae64e0a6e5ad7048ef9fe951b6bc67d9ebb35c98a1c615d510a9e",
        ),
        "3-OS deterministic reference blake3 .lmnkp length & BLAKE3 diverged"
    );
}

#[test]
fn all_example_lmnk_specs_execute_inside_runtime_and_verify_hierarchy_timescale() {
    use liminika_kernel::{KernelInput, StepBudget};
    use liminika_liminal::{
        LACUNA_CODE_EXTERIOR, LACUNA_CODE_INTERIOR, LogicalEpoch, PULSE_FLAG_NOMINAL_RETURN,
        ScopeFrame, TemporalKind,
    };
    use liminika_runtime::{
        AbsenceClockMode, DecayUnitSec, MapFilter, NoopStateStore, Runtime, SpaceId,
        StaticTelemetrySource, StepRequest, WallClockSec,
    };

    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .and_then(Path::parent)
        .expect("workspace root");
    let origin = WallClockSec::new(1_700_000_000);
    let telemetry = StaticTelemetrySource::new([2_000, 2_000]);

    let mut saw_hierarchy_timescale = false;
    for rel in [
        "examples/spec/composite_demo.lmnk",
        "examples/spec/dialogue_space.lmnk",
        "examples/spec/hierarchy_timescale.lmnk",
    ] {
        let src = fs::read_to_string(root.join(rel)).expect("read example .lmnk");
        let (_doc, bp, _graph) = compile_lmnk_source_to_graph(
            &src,
            rel,
            default_runtime_bounds(),
            default_runtime_residual(),
        )
        .expect("compile example .lmnk");

        let mut rt = Runtime::new(
            &bp,
            Box::new(NoopStateStore::new()),
            8,
            DecayUnitSec::DISABLED,
            origin,
        )
        .expect("build Runtime from example .lmnk");

        let mut nominal_in = KernelInput::empty();
        nominal_in.scope = ScopeFrame::new(0b01, 0b01, 0);
        nominal_in.observations[0].locality_sig = 0x0A0B_0C0D;
        nominal_in.observations[0].lacuna_code = LACUNA_CODE_INTERIOR;
        nominal_in.observations[0].confidence_q7 = 100;
        let mut budget = StepBudget::new(4);
        let out = rt
            .step_space(
                StepRequest {
                    focus_id: SpaceId(0),
                    base_input: &nominal_in,
                    query_sig: 0x0A0B_0C0D,
                    telemetry: &telemetry,
                    hop_budget: &mut budget,
                    now_unix_sec: origin,
                },
                None,
            )
            .expect("step root in Runtime");
        assert_eq!(out.pulse.epoch_id, LogicalEpoch::new(1));

        if rel.ends_with("hierarchy_timescale.lmnk") {
            saw_hierarchy_timescale = true;
            // Verify depth 0/1 physical clocks, depth 2 ParentTurns(4), Timeless baseline, and
            // problem-triggered non-unfolding CrossBoundaryLink consultation.
            let graph = rt.graph();
            assert_eq!(graph.len(), 4);
            assert_eq!(graph.node(SpaceId(0)).unwrap().depth, 0);
            assert_eq!(graph.node(SpaceId(1)).unwrap().depth, 1);
            assert_eq!(graph.node(SpaceId(2)).unwrap().depth, 2);
            assert_eq!(
                graph.node(SpaceId(2)).unwrap().absence_mode,
                AbsenceClockMode::ParentTurns(4)
            );
            assert_eq!(
                graph.node(SpaceId(3)).unwrap().temporal_kind,
                TemporalKind::Timeless
            );
            assert_eq!(graph.cross_links(SpaceId(2)).len(), 1);
            assert_eq!(graph.cross_links(SpaceId(2))[0].target, SpaceId(3));

            // Nominal turn on depth-2 fast_monitor -> 0 timeless link consultations.
            let mut b_nominal = StepBudget::new(4);
            let fm_nominal = rt
                .step_space(
                    StepRequest {
                        focus_id: SpaceId(2),
                        base_input: &nominal_in,
                        query_sig: 0x2A2B_2C2D,
                        telemetry: &telemetry,
                        hop_budget: &mut b_nominal,
                        now_unix_sec: origin.saturating_add_sec(1),
                    },
                    None,
                )
                .expect("fast_monitor nominal");
            assert_ne!(fm_nominal.pulse.pulse_flags & PULSE_FLAG_NOMINAL_RETURN, 0);
            assert_eq!(fm_nominal.timeless_links_consulted, 0);

            // Problem turn on fast_monitor -> consults stable_baseline once, local_epoch += 1,
            // and stable_baseline stays at epoch 0.
            let mut prob_in = nominal_in;
            prob_in.scope = ScopeFrame::new(0b11, 0b11, 0);
            prob_in.observations[1].locality_sig = 0x3A3B_3C3D;
            prob_in.observations[1].lacuna_code = LACUNA_CODE_EXTERIOR;
            prob_in.observations[1].conflict_q7 = 48;
            prob_in.observations[1].confidence_q7 = 96;
            let mut b_prob = StepBudget::new(4);
            let fm_prob = rt
                .step_space(
                    StepRequest {
                        focus_id: SpaceId(2),
                        base_input: &prob_in,
                        query_sig: 0x3A3B_3C3D,
                        telemetry: &telemetry,
                        hop_budget: &mut b_prob,
                        now_unix_sec: origin.saturating_add_sec(2),
                    },
                    None,
                )
                .expect("fast_monitor problem");
            assert_eq!(fm_prob.timeless_links_consulted, 1);
            assert_eq!(fm_prob.pulse.epoch_id, LogicalEpoch::new(2));
            let local_view = rt.whole_view(liminika_runtime::TelemetryScope::LocalInclusive);
            assert_eq!(
                local_view
                    .space_epoch_header(SpaceId(3))
                    .unwrap()
                    .local_epoch,
                LogicalEpoch::ZERO
            );

            let live_mmd = local_view.render_live_mermaid(MapFilter::All);
            assert!(live_mmd.contains("-.->"));
            assert!(live_mmd.contains("TIMELESS"));
        }
    }
    assert!(
        saw_hierarchy_timescale,
        "expected examples/spec/hierarchy_timescale.lmnk to be exercised"
    );
}

#[test]
fn real_disk_lmnkl_v1_epoch_reload_matches_ram_lru_hit_bit_exact() {
    use liminika_kernel::{KernelInput, StepBudget};
    use liminika_liminal::{LACUNA_CODE_INTERIOR, LogicalEpoch, ScopeFrame};
    use liminika_runtime::{
        DecayUnitSec, PersistenceMode, Runtime, SpaceId, StaticTelemetrySource, StepRequest,
        WallClockSec,
    };

    let src = r#"
lmnk 1.0
space root {
    zone = confined
    role = anchor
    cadence = 60s
    state = "local/root.lmnkl"
}

space branch {
    parents = root:1
    zone = confined
    role = subspace
    cadence = 60s
    state = "local/branch.lmnkl"
}

space leaf {
    parents = branch:1
    zone = confined
    role = temporal
    parent_decay_epochs = 2
    state = "local/leaf.lmnkl"
}
"#;
    let (_doc, bp, _graph) = compile_lmnk_source_to_graph(
        src,
        "parity.lmnk",
        default_runtime_bounds(),
        default_runtime_residual(),
    )
    .expect("compile parity .lmnk");

    let dir_ram = unique_temp_dir("runtime_ram_parity");
    let dir_disk = unique_temp_dir("runtime_disk_parity");
    let origin = WallClockSec::new(1_700_000_000);
    let telemetry = StaticTelemetrySource::new([2_000, 2_000]);

    let make_in = |sig: u32| {
        let mut inp = KernelInput::empty();
        inp.scope = ScopeFrame::new(0b01, 0b01, 0);
        inp.observations[0].locality_sig = sig;
        inp.observations[0].lacuna_code = LACUNA_CODE_INTERIOR;
        inp.observations[0].confidence_q7 = 100;
        inp
    };

    let run_workload = |dir: &Path, lru_cap: usize| {
        let store = TestSealedStore::new(
            dir.to_path_buf(),
            PersistenceMode::Persistent,
            IntegrityPolicy::RequireContentHash,
        );
        let mut rt = Runtime::new(&bp, Box::new(store), lru_cap, DecayUnitSec::new(60), origin)
            .expect("runtime");

        // 1. Step branch (epoch 1) and leaf (cold birth at parent_epoch=1 -> delta=0).
        let mut b = StepBudget::new(4);
        let _ = rt
            .step_space(
                StepRequest {
                    focus_id: SpaceId(1),
                    base_input: &make_in(0x1111_2222),
                    query_sig: 0x1111_2222,
                    telemetry: &telemetry,
                    hop_budget: &mut b,
                    now_unix_sec: origin,
                },
                None,
            )
            .unwrap();
        let mut b = StepBudget::new(4);
        let _ = rt
            .step_space(
                StepRequest {
                    focus_id: SpaceId(2),
                    base_input: &make_in(0x3333_4444),
                    query_sig: 0x3333_4444,
                    telemetry: &telemetry,
                    hop_budget: &mut b,
                    now_unix_sec: origin,
                },
                None,
            )
            .unwrap();

        // 2. Step branch 6 more times (advancing branch epoch from 1 -> 7, delta = 6 -> 3
        //    ParentTurns(2) absence decay ticks on leaf; with lru_cap=1, leaf is evicted to SSD!).
        for step_i in 1..=6u64 {
            let mut b = StepBudget::new(4);
            let _ = rt
                .step_space(
                    StepRequest {
                        focus_id: SpaceId(1),
                        base_input: &make_in(0x1111_2222),
                        query_sig: 0x1111_2222,
                        telemetry: &telemetry,
                        hop_budget: &mut b,
                        now_unix_sec: origin.saturating_add_sec(step_i * 10),
                    },
                    None,
                )
                .unwrap();
        }

        // 3. Wake leaf: RAM hit (lru_cap=4) vs real SSD `.lmnkl` v3 reload (lru_cap=1).
        let mut b = StepBudget::new(4);
        let out = rt
            .step_space(
                StepRequest {
                    focus_id: SpaceId(2),
                    base_input: &make_in(0x3333_4444),
                    query_sig: 0x3333_4444,
                    telemetry: &telemetry,
                    hop_budget: &mut b,
                    now_unix_sec: origin.saturating_add_sec(120),
                },
                None,
            )
            .unwrap();
        let hdr = rt
            .whole_view(liminika_runtime::TelemetryScope::LocalInclusive)
            .space_epoch_header(SpaceId(2))
            .unwrap();
        let st = rt
            .resident_state(SpaceId(2), liminika_runtime::TelemetryScope::LocalInclusive)
            .unwrap()
            .clone();
        (out, hdr, st)
    };

    let (out_ram, hdr_ram, st_ram) = run_workload(&dir_ram, 4);
    let (out_disk, hdr_disk, st_disk) = run_workload(&dir_disk, 1);

    assert_eq!(out_ram.absence_ticks, 3);
    assert_eq!(out_disk.absence_ticks, 3);
    assert_eq!(out_ram.pulse.parent_delta_epochs, 6);
    assert_eq!(out_disk.pulse.parent_delta_epochs, 6);
    assert_eq!(out_ram.pulse, out_disk.pulse);
    assert_eq!(hdr_ram, hdr_disk);
    assert_eq!(hdr_disk.last_seen_parent_epoch, LogicalEpoch::new(7));
    assert_eq!(hdr_disk.phase_window_bits, (1u32 << 6) | 1);
    assert_eq!(st_ram, st_disk);

    let _ = fs::remove_dir_all(&dir_ram);
    let _ = fs::remove_dir_all(&dir_disk);
}

#[test]
fn multi_parent_paged_vs_unpaged_lmnkl_v1_reload_bit_exact_parity() {
    use liminika_kernel::{KernelInput, StepBudget};
    use liminika_liminal::{LACUNA_CODE_INTERIOR, LogicalEpoch, ScopeFrame};
    use liminika_runtime::{
        DecayUnitSec, PersistenceMode, RUNTIME_BOUND_AXES, Runtime, SpaceId, StaticTelemetrySource,
        StepRequest, WallClockSec,
    };

    let src = r#"
lmnk 1.0
space root {
    zone = confined
    role = anchor
    cadence = 60s
    state = "local/mp_root.lmnkl"
}
space p0 {
    parents = root:1
    zone = confined
    role = subspace
    cadence = 60s
    state = "local/mp_p0.lmnkl"
}
space p1 {
    parents = root:2
    zone = confined
    role = subspace
    cadence = 60s
    state = "local/mp_p1.lmnkl"
}
space p2 {
    parents = root:3
    zone = confined
    role = subspace
    cadence = 60s
    state = "local/mp_p2.lmnkl"
}
space join_leaf {
    parents = p0:1 | p1:1 | p2:1
    zone = confined
    role = temporal
    parent_decay_epochs = 2
    state = "local/mp_join_leaf.lmnkl"
}
"#;
    let (_doc, bp, _graph) = compile_lmnk_source_to_graph(
        src,
        "mp_parity.lmnk",
        default_runtime_bounds(),
        default_runtime_residual(),
    )
    .expect("compile multi-parent parity .lmnk");

    let dir_ram = unique_temp_dir("mp_ram_parity");
    let dir_disk = unique_temp_dir("mp_disk_parity");
    let origin = WallClockSec::new(1_700_000_000);
    let telemetry = StaticTelemetrySource::new([2_000, 2_000]);

    let make_in = |sig: u32| {
        let mut inp = KernelInput::empty();
        inp.scope = ScopeFrame::new(0b01, 0b01, 0);
        inp.observations[0].locality_sig = sig;
        inp.observations[0].lacuna_code = LACUNA_CODE_INTERIOR;
        inp.observations[0].confidence_q7 = 100;
        inp
    };

    let run_workload = |dir: &Path, lru_cap: usize| {
        let store = TestSealedStore::new(
            dir.to_path_buf(),
            PersistenceMode::Persistent,
            IntegrityPolicy::RequireContentHash,
        );
        let mut rt = Runtime::new(&bp, Box::new(store), lru_cap, DecayUnitSec::new(60), origin)
            .expect("runtime");

        // 1. Seed each parent (p0=1, p1=2, p2=3) and step join_leaf once so it records [1,2,3,0].
        let step_n = |rt: &mut Runtime, id: SpaceId, sig: u32, count: u64, t_base: u64| {
            for k in 0..count {
                let mut b = StepBudget::new(4);
                let _ = rt
                    .step_space(
                        StepRequest {
                            focus_id: id,
                            base_input: &make_in(sig),
                            query_sig: sig,
                            telemetry: &telemetry,
                            hop_budget: &mut b,
                            now_unix_sec: origin.saturating_add_sec(t_base + k * 5),
                        },
                        None,
                    )
                    .unwrap();
            }
        };
        step_n(&mut rt, SpaceId(1), 0x1010_0001, 1, 0);
        step_n(&mut rt, SpaceId(2), 0x1010_0002, 2, 10);
        step_n(&mut rt, SpaceId(3), 0x1010_0003, 3, 20);
        step_n(&mut rt, SpaceId(4), 0x2020_0004, 1, 35);

        // 2. Advance parents asymmetrically (p0:+2 -> 3, p1:+4 -> 6, p2:+6 -> 9). With lru_cap=1,
        //    join_leaf is evicted and persisted through real SpaceStateMeta v1 Slot Seal.
        step_n(&mut rt, SpaceId(1), 0x1010_0001, 2, 40);
        step_n(&mut rt, SpaceId(2), 0x1010_0002, 4, 60);
        step_n(&mut rt, SpaceId(3), 0x1010_0003, 6, 90);

        // 3. Reload join_leaf and compare unpaged RAM vs paged disk reload bit-for-bit.
        let mut b = StepBudget::new(4);
        let out = rt
            .step_space(
                StepRequest {
                    focus_id: SpaceId(4),
                    base_input: &make_in(0x2020_0004),
                    query_sig: 0x2020_0004,
                    telemetry: &telemetry,
                    hop_budget: &mut b,
                    now_unix_sec: origin.saturating_add_sec(150),
                },
                None,
            )
            .unwrap();
        let st = rt
            .resident_state(SpaceId(4), liminika_runtime::TelemetryScope::LocalInclusive)
            .unwrap()
            .clone();
        (out, st)
    };

    let (out_ram, st_ram) = run_workload(&dir_ram, 16);
    let (out_disk, st_disk) = run_workload(&dir_disk, 1);

    assert_eq!(out_ram.pulse, out_disk.pulse);
    assert_eq!(out_ram.absence_ticks, out_disk.absence_ticks);
    assert_eq!(st_ram, st_disk);
    assert_eq!(
        st_disk.meta.last_seen_parent_epochs,
        [
            LogicalEpoch::new(3),
            LogicalEpoch::new(6),
            LogicalEpoch::new(9),
            LogicalEpoch::ZERO,
        ]
    );
    assert_eq!(st_disk.meta.bound_axis_count, RUNTIME_BOUND_AXES as u8);

    let _ = fs::remove_dir_all(&dir_ram);
    let _ = fs::remove_dir_all(&dir_disk);
}

#[test]
fn audit_store_zip_framing_detach_crc_security_sections_and_verify_lmnkp() {
    use liminika_core::{
        CONTAINER_PROFILE_STATE, SECTION_KIND_CONTENT_HASH, SECTION_KIND_KERNEL_STATE,
        encode_container,
    };

    // 1. P1-1: Strict ZIP framing (reject non-empty CD extra, non-0x4C4D LFH extra, non-zero
    //    0x4C4D padding, non-zero cd_external_attr, and LFH/CD mod_time mismatch).
    let mut b = LmnkPackageBuilder::new();
    b.add_entry("payload.bin", b"deterministic".to_vec(), false)
        .expect("add entry");
    let valid_zip = b.build().expect("build valid zip");
    let cd_sig = 0x0201_4B50u32.to_le_bytes();
    let cd_pos = valid_zip
        .windows(4)
        .position(|w| w == cd_sig)
        .expect("locate CD header");

    // 1a. Non-zero `cd_external_attr` (offset +38..+42 in CD header).
    let mut bad_attr = valid_zip.clone();
    bad_attr[cd_pos + 38..cd_pos + 42].copy_from_slice(&0x0000_0001u32.to_le_bytes());
    assert_eq!(
        LmnkPackageOwned::from_bytes(bad_attr).unwrap_err(),
        LmnkPackageError::UnsupportedFeature
    );

    // 1b. LFH/CD `mod_time` mismatch (offset +10..+12 in LFH).
    let mut bad_time = valid_zip.clone();
    bad_time[10..12].copy_from_slice(&0x1234u16.to_le_bytes());
    assert_eq!(
        LmnkPackageOwned::from_bytes(bad_time).unwrap_err(),
        LmnkPackageError::HeaderMismatch
    );

    // 1c. Non-empty CD extra field (inject 4 bytes after CD name and update EOCD cd_size).
    let mut bad_cd_extra = valid_zip.clone();
    let eocd_sig = 0x0605_4B50u32.to_le_bytes();
    let eocd_pos = bad_cd_extra
        .windows(4)
        .position(|w| w == eocd_sig)
        .expect("locate EOCD");
    bad_cd_extra[cd_pos + 30..cd_pos + 32].copy_from_slice(&4u16.to_le_bytes());
    let old_cd_size = u32::from_le_bytes(
        bad_cd_extra[eocd_pos + 12..eocd_pos + 16]
            .try_into()
            .unwrap(),
    );
    bad_cd_extra[eocd_pos + 12..eocd_pos + 16].copy_from_slice(&(old_cd_size + 4).to_le_bytes());
    bad_cd_extra.splice(eocd_pos..eocd_pos, [0xAA, 0xBB, 0xCC, 0xDD]);
    assert_eq!(
        LmnkPackageOwned::from_bytes(bad_cd_extra).unwrap_err(),
        LmnkPackageError::UnsupportedFeature
    );

    // 1d. Non-`0x4C4D` LFH extra TLV (aligned entry has a 0x4C4D extra record; mutate its tag).
    let mut aligned_b = LmnkPackageBuilder::new();
    aligned_b
        .add_entry("aligned.bin", b"aligned64".to_vec(), true)
        .expect("add aligned entry");
    let aligned_zip = aligned_b.build().expect("build aligned zip");
    let lfh_name_len = u16::from_le_bytes([aligned_zip[26], aligned_zip[27]]) as usize;
    let lfh_extra_len = u16::from_le_bytes([aligned_zip[28], aligned_zip[29]]) as usize;
    assert!(
        lfh_extra_len >= 4,
        "aligned entry must carry 0x4C4D extra TLV"
    );
    let mut bad_tlv_id = aligned_zip.clone();
    bad_tlv_id[30 + lfh_name_len..30 + lfh_name_len + 2].copy_from_slice(&0x5555u16.to_le_bytes());
    assert_eq!(
        LmnkPackageOwned::from_bytes(bad_tlv_id).unwrap_err(),
        LmnkPackageError::UnsupportedFeature
    );
    if lfh_extra_len > 4 {
        let mut bad_tlv_pad = aligned_zip.clone();
        bad_tlv_pad[30 + lfh_name_len + 4] = 0xFF;
        assert_eq!(
            LmnkPackageOwned::from_bytes(bad_tlv_pad).unwrap_err(),
            LmnkPackageError::MalformedArchive
        );
    }

    // 2. P1-2: `detach_local()` preserves bit-exact `public_base_crc32()` even when a confined
    //    child precedes a portable child and when `observes` is declared on a portable space.
    let spec_local_first = r#"
lmnk 1.0
space hub {
    role = anchor
    port p_anchor { slot = 0 role = anchor }
    port p_slot1 { slot = 1 role = subspace }
    port p_slot2 { slot = 2 role = subspace }
    port p_slot3 { slot = 3 role = subspace }

    space priv_confined {
        zone = confined
        tags = secret
    }

    space pub_worker {
        observes = pub_rules
    }

    space pub_rules {
        temporal = timeless
        role = timeless
    }
}
"#;
    let full_doc = parse_and_validate_lmnk(spec_local_first).expect("parse local-first spec");
    let detached_doc = full_doc.detach_local();
    let (_, _, full_graph) = compile_lmnk_source_to_graph(
        spec_local_first,
        "local_first.lmnk",
        default_runtime_bounds(),
        default_runtime_residual(),
    )
    .expect("compile full graph");
    let (_, _, det_graph) = compile_lmnk_source_to_graph(
        &detached_doc.render_canonical(),
        "local_first.lmnk",
        default_runtime_bounds(),
        default_runtime_residual(),
    )
    .expect("compile detached graph");
    assert_eq!(
        full_graph.public_base_crc32(),
        det_graph.public_base_crc32(),
        "P1-2: public_base_crc32 must be invariant under detach_local regardless of local_only order"
    );

    // 3. P1-6: Reject security section (`0xFF01`) with `flags != 0` at container encode/parse
    //    and non-security sections placed after security sections.
    let payload = [0x11u8; 16];
    let digest = compute_digest_bytes(HashAlgorithm::Blake3, &payload);
    let mut bad_sec_flags = vec![0u8; 512];
    assert!(
        encode_container(
            CONTAINER_PROFILE_STATE,
            CONTAINER_FLAG_SNAPSHOT,
            0x1234_5678,
            0,
            &[
                SectionInput {
                    kind: SECTION_KIND_KERNEL_STATE,
                    flags: 0,
                    payload: &payload,
                },
                SectionInput {
                    kind: SECTION_KIND_CONTENT_HASH,
                    flags: 1, // non-zero flags rejected fail-closed at Lv.2
                    payload: &digest,
                },
            ],
            &mut bad_sec_flags,
        )
        .is_err()
    );

    let mut bad_order = vec![0u8; 512];
    let n2 = encode_container(
        CONTAINER_PROFILE_STATE,
        CONTAINER_FLAG_SNAPSHOT,
        0x1234_5678,
        0,
        &[
            SectionInput {
                kind: SECTION_KIND_CONTENT_HASH,
                flags: 0,
                payload: &digest,
            },
            SectionInput {
                kind: SECTION_KIND_KERNEL_STATE,
                flags: 0,
                payload: &payload,
            },
        ],
        &mut bad_order,
    )
    .expect("write misordered container");
    bad_order.truncate(n2);
    assert!(matches!(
        verify_container_integrity_with_port(
            &bad_order,
            &IntegrityPolicy::RequireContentHash,
            &AuditedCryptoProvider,
            &AuditedCryptoProvider,
        ),
        Err(IntegrityError::MalformedPayload)
    ));

    // Non-canonical case variant of reserved integrity entry (`INTEGRITY.BLAKE3`) rejected.
    let case_entries: [(&str, &[u8]); 1] = [("INTEGRITY.BLAKE3", &[0u8; 32])];
    assert!(matches!(
        verify_archive_entries_integrity_with_port(
            &case_entries,
            &IntegrityPolicy::RequireContentHash,
            &AuditedCryptoProvider,
            &AuditedCryptoProvider,
        ),
        Err(IntegrityError::MalformedPayload)
    ));

    // 4. Option A-1: `verify_lmnkp` rejects undeclared surplus entries even with valid hash/sig.
    let kp = SigningKeyPair::generate().expect("keygen");
    let vk = kp.verifying_key();
    let minimal_spec = "lmnk 1.0\nspace root { role = anchor }\n";
    let mut bad_pkg = LmnkPackageBuilder::new();
    bad_pkg
        .add_entry(LMNKP_ENTRY_SOURCE, minimal_spec.as_bytes().to_vec(), false)
        .unwrap();
    bad_pkg
        .add_entry("surplus.json", b"not-allowed".to_vec(), false)
        .unwrap();
    let bad_pkg_bytes = bad_pkg
        .build_sealed_with_port(HashAlgorithm::Blake3, &AuditedCryptoProvider, Some(&kp))
        .unwrap();
    assert_eq!(
        verify_lmnkp(bad_pkg_bytes, &IntegrityPolicy::RequireSignature(vk)).unwrap_err(),
        LmnkPackageError::MalformedArchive
    );
}

#[test]
fn lmnk_metamorphic_canonical_and_local_order_invariance() {
    use liminika_runtime::TopologyGraph;
    use liminika_spec::parse_and_validate_lmnk;

    struct SplitMix(u64);
    impl SplitMix {
        fn next_u32(&mut self) -> u32 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            ((z ^ (z >> 31)) >> 32) as u32
        }
    }

    let mut rng = SplitMix(0x14_CAFE_BABE_0001);
    for seed_idx in 0..48usize {
        let local_count = ((rng.next_u32() % 3) + 2) as usize; // 2..=4 confined children
        let mut local_blocks: Vec<String> = Vec::with_capacity(local_count);
        for i in 0..local_count {
            let slot = 3 + i;
            let sig = 0x4000_0000u32 ^ rng.next_u32();
            local_blocks.push(format!(
                "space local_child_{i} {{\n\
                 \x20   parents = root_{seed_idx}:{slot}\n\
                 \x20   zone = confined\n\
                 \x20   role = subspace | temporal\n\
                 \x20   state = \"state/local_{seed_idx}_{i}.lmnkl\"\n\
                 \x20   sig_hint = 0x{sig:08X}\n\
                 }}\n"
            ));
        }

        let build_doc = |blocks: &[String]| -> String {
            let mut s = format!(
                "lmnk 1.0\n\
                 space root_{seed_idx} {{\n\
                 \x20   role = anchor\n\
                 \x20   sig_hint = 0x10203040\n\
                 \x20   port p_anchor {{ slot = 0 role = anchor tags = pinned_guard restrict = pinned }}\n\
                 \x20   port p_pub {{ slot = 1 role = subspace }}\n\
                 \x20   port p_sub2 {{ slot = 2 role = subspace }}\n"
            );
            for i in 0..blocks.len() {
                let slot = 3 + i;
                s.push_str(&format!(
                    "    port p_loc_{i} {{ slot = {slot} role = subspace }}\n"
                ));
            }
            s.push_str(&format!(
                "    lane main_lane {{ ports = p_anchor | p_pub required = p_anchor bypass_ok = true }}\n\
                 }}\n\
                 space portable_child {{\n\
                 \x20   parents = root_{seed_idx}:p_pub\n\
                 \x20   role = subspace\n\
                 \x20   sig_hint = 0x20304050\n\
                 }}\n"
            ));
            for blk in blocks {
                s.push_str(blk);
            }
            s
        };

        let src_a = build_doc(&local_blocks);
        let doc_a = parse_and_validate_lmnk(&src_a).expect("parse original .lmnk");

        // 1. Canonical round-trip & idempotence.
        let canon_a = doc_a.render_canonical();
        let reparsed_a = parse_and_validate_lmnk(&canon_a).expect("reparse canonical");
        assert_eq!(reparsed_a.render_canonical(), canon_a);

        // 2. Shuffle declaration order of local_only child spaces (metamorphic equivalence).
        let mut shuffled = local_blocks.clone();
        shuffled.reverse();
        if shuffled.len() > 2 {
            shuffled.swap(0, 1);
        }
        let src_b = build_doc(&shuffled);
        let doc_b = parse_and_validate_lmnk(&src_b).expect("parse shuffled .lmnk");

        let det_a = doc_a.detach_local();
        let det_b = doc_b.detach_local();
        assert_eq!(
            det_a.render_canonical(),
            det_b.render_canonical(),
            "seed={seed_idx}: detach_local canonical render must be invariant to local_only order"
        );

        let bp_a = compile_spec_to_blueprint(
            &doc_a,
            "a.lmnk",
            default_runtime_bounds(),
            default_runtime_residual(),
        )
        .expect("compile a");
        let bp_b = compile_spec_to_blueprint(
            &doc_b,
            "b.lmnk",
            default_runtime_bounds(),
            default_runtime_residual(),
        )
        .expect("compile b");
        let bp_det = compile_spec_to_blueprint(
            &det_a,
            "det.lmnk",
            default_runtime_bounds(),
            default_runtime_residual(),
        )
        .expect("compile detached");

        let crc_a = TopologyGraph::from_blueprint(&bp_a)
            .unwrap()
            .public_base_crc32();
        let crc_b = TopologyGraph::from_blueprint(&bp_b)
            .unwrap()
            .public_base_crc32();
        let crc_det = TopologyGraph::from_blueprint(&bp_det)
            .unwrap()
            .public_base_crc32();
        assert_eq!(
            crc_a, crc_b,
            "seed={seed_idx}: public_base_crc32 changed under local shuffle"
        );
        assert_eq!(
            crc_a, crc_det,
            "seed={seed_idx}: public_base_crc32 changed after detach_local"
        );
    }

    // 3. Corrupted `.lmnk` truncation / syntax mutations must fail closed cleanly.
    let corrupted_cases = [
        "",
        "space broken {",
        "space root { role = anchor } trailing_junk",
        "space root { role = anchor sig_hint = 0xZZZZ }",
    ];
    for bad in corrupted_cases {
        assert!(parse_and_validate_lmnk(bad).is_err());
    }
}
