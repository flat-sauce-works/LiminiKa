// name: crates/store/tests/spec_and_package.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Integration proofs for structure-only `.lmnk` spec (`liminika-spec`), `spec_bridge`,
//! `.lmnkp` triple hard-reject packer/verifier, SHA-256 / BLAKE3 + Ed25519 integrity, and
//! validation of all `examples/spec/*.lmnk` blueprints.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use liminika_core::{
    CONTAINER_FLAG_IMMUTABLE, CONTAINER_FLAG_LOCAL, CONTAINER_FLAG_PORTABLE_PACKAGE,
    CONTAINER_FLAG_SNAPSHOT, SECTION_KIND_TRACE_BANK, SectionInput,
};
use liminika_host::{
    AtlasBlueprint, AtlasError, PageLocator, SpaceBlueprint, TopologyAtlas, WallClockSec,
};
use liminika_kernel::{
    LANE_FLAG_BYPASS_OK, LaneSpec, PORT_ROLE_ANCHOR, PORT_ROLE_HYPOTHESIS, PORT_ROLE_SUBSPACE,
    PortSpec, SpaceTopology, TOPOLOGY_FLAG_ALLOW_BYPASS,
};
use liminika_liminal::{POLICY_TAG_PINNED_GUARD, PolicyTag, RESTRICT_PINNED, TagClause};
use liminika_spec::{SpecErrorKind, parse_and_validate_lmnk};
use liminika_store::{
    HashAlgorithm, IntegrityError, IntegrityPolicy, IntegrityTrustLevel, LMNKP_ENTRY_SOURCE,
    LmnkPackageBuilder, LmnkPackageError, LmnkPackageOwned, SigningKeyPair,
    compile_lmnk_source_to_atlas, compute_digest_bytes, default_host_bounds,
    default_host_resonance, digest_to_hex, pack_lmnk_to_lmnkp, seal_container_sections,
    seal_container_sections_with_hash, verify_lmnkp,
};

fn unique_temp_dir(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "liminika_phase4b_{label}_{}_{nanos}",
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

    let sha_payload = b"immutable-anchor-table-v07-sha256-bytes";
    let blake_payload = b"immutable-projection-table-v07-blake3-bytes";
    fs::write(assets_dir.join("anchor_sha.bin"), sha_payload).expect("write sha asset");
    fs::write(assets_dir.join("proj_blake.bin"), blake_payload).expect("write blake asset");

    let sha_hex = digest_to_hex(&compute_digest_bytes(HashAlgorithm::Sha256, sha_payload));
    let blake_hex = digest_to_hex(&compute_digest_bytes(HashAlgorithm::Blake3, blake_payload));

    // Deliberately place the `local_only` sibling BEFORE the portable sibling so index shifting
    // would break `public_base_crc32` if public digests depended on raw mixed SpaceId numbers.
    let src = format!(
        r#"
resource anchor_tbl {{
    path = "assets/anchor_sha.bin"
    sha256 = "{sha_hex}"
}}

resource proj_tbl {{
    path = "assets/proj_blake.bin"
    blake3 = "{blake_hex}"
}}

space hub_root {{
    role = anchor
    allow_bypass = true
    allow_zoom = true
    state = "state/hub_root.lmnkl"
    evaporation_unit_sec = 3600
    uses = anchor_tbl

    space private_before_portable {{
        parent_port = 1
        role = subspace | temporal
        local_only = true
        restrict = local_only | no_egress
        state = "state/private.lmnkl"
        sig_hint = 0xDEADBEEF
    }}

    space portable_branch {{
        parent_port = 2
        role = subspace
        allow_bypass = true
        sig_hint = 0x11223344
        evaporation_unit_sec = 600
        uses = proj_tbl
    }}
}}
"#
    );

    let (_doc_full, _bp_full, atlas_full) = compile_lmnk_source_to_atlas(
        &src,
        LMNKP_ENTRY_SOURCE,
        default_host_bounds(),
        default_host_resonance(),
    )
    .expect("compile full atlas");
    assert_eq!(atlas_full.len(), 3);

    let kp = SigningKeyPair::generate().expect("keygen");
    let wrong_kp = SigningKeyPair::generate().expect("wrong keygen");

    // 1. Packing with `detach_local = false` must hard-reject local contamination.
    assert!(matches!(
        pack_lmnk_to_lmnkp(&src, Some(&dir), false, HashAlgorithm::Sha256, Some(&kp)),
        Err(LmnkPackageError::LocalContamination(_))
    ));

    // 2. Packing with `detach_local = true` succeeds for both SHA-256 and BLAKE3 + Ed25519.
    for algo in [HashAlgorithm::Sha256, HashAlgorithm::Blake3] {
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

        // Rebuilt portable Atlas must match original full Atlas `public_base_crc32()` bit-for-bit.
        let (_bp_portable, atlas_portable) = verified
            .rebuild_atlas(default_host_bounds(), default_host_resonance())
            .expect("rebuild portable atlas");
        assert_eq!(atlas_portable.len(), 2);
        assert_eq!(
            atlas_portable.public_base_crc32(),
            atlas_full.public_base_crc32(),
            "public_base_crc32 must stay bit-for-bit invariant across --detach-local"
        );
        assert_ne!(
            atlas_portable.active_map_crc32(),
            atlas_full.active_map_crc32(),
            "active_map_crc32 must reflect detached local overlay"
        );

        // Sealed immutable resource payloads match byte-for-byte and are 64B-aligned.
        let got_sha = verified
            .extract_immutable_resource("anchor_tbl", &policy)
            .expect("extract anchor_tbl");
        let got_blake = verified
            .extract_immutable_resource("proj_tbl", &policy)
            .expect("extract proj_tbl");
        assert_eq!(got_sha, sha_payload);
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
            Err(LmnkPackageError::MalformedArchive(_))
        ));
    }

    // 3. Mismatched immutable resource digest fails closed during pack.
    fs::write(assets_dir.join("anchor_sha.bin"), b"corrupted-asset-bytes").expect("corrupt asset");
    assert!(matches!(
        pack_lmnk_to_lmnkp(&src, Some(&dir), true, HashAlgorithm::Sha256, Some(&kp)),
        Err(LmnkPackageError::ResourceDigestMismatch { .. })
    ));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_portable_under_local_parent_rejected_at_spec_and_atlas_layers() {
    // 1. Spec layer rejects portable child declared under a local_only parent.
    let bad_spec = r#"
space local_parent {
    local_only = true
    allow_zoom = true

    space portable_child {
        parent_port = 1
    }
}
"#;
    let err = parse_and_validate_lmnk(bad_spec).unwrap_err();
    assert_eq!(err.kind, SpecErrorKind::PortableUnderLocalParent);

    // 2. Programmatic TopologyAtlas layer also rejects portable child under local_only parent.
    let mut topo = SpaceTopology::empty();
    topo.flags = TOPOLOGY_FLAG_ALLOW_BYPASS;
    topo.port_count = 2;
    topo.ports[0] = PortSpec::new(
        PolicyTag::new(POLICY_TAG_PINNED_GUARD),
        RESTRICT_PINNED,
        PORT_ROLE_ANCHOR,
    );
    topo.ports[1] = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_HYPOTHESIS);
    topo.recompute_masks();
    topo.lane_count = 1;
    topo.lanes[0] = LaneSpec::new(0b11, 0b01, 64, LANE_FLAG_BYPASS_OK);
    topo.tag_clauses[0] = TagClause::TAINTED_EGRESS_TRIAD;

    let bp = AtlasBlueprint {
        spaces: vec![
            SpaceBlueprint {
                name: "local_p".to_string(),
                parent: None,
                parent_port: 0,
                role_flags: PORT_ROLE_ANCHOR,
                is_local_only: true,
                locality_sig_hint: 0,
                topology: topo,
                bound_specs: default_host_bounds(),
                resonance: default_host_resonance(),
                page_locator: PageLocator {
                    blueprint_rel: "local.lmnk".to_string(),
                    state_rel: None,
                },
                executor_slot: None,
                evaporation_unit_sec: None,
            },
            SpaceBlueprint {
                name: "portable_c".to_string(),
                parent: Some(0),
                parent_port: 1,
                role_flags: PORT_ROLE_SUBSPACE,
                is_local_only: false,
                locality_sig_hint: 0,
                topology: topo,
                bound_specs: default_host_bounds(),
                resonance: default_host_resonance(),
                page_locator: PageLocator {
                    blueprint_rel: "portable.lmnk".to_string(),
                    state_rel: None,
                },
                executor_slot: None,
                evaporation_unit_sec: None,
            },
        ],
    };
    assert_eq!(
        TopologyAtlas::from_blueprint(&bp).unwrap_err(),
        AtlasError::PortableUnderLocalParent {
            space_index: 1,
            parent_index: 0,
        }
    );
}

#[test]
fn test_lmnkp_triple_hard_reject_and_path_guard_walls() {
    let mut builder = LmnkPackageBuilder::new();

    // Wall 1: `.lmnkl` extension hard-rejected (case-insensitive).
    assert!(matches!(
        builder.add_entry("state/private.LMNKL", b"anything".to_vec(), false),
        Err(LmnkPackageError::LocalContamination(_))
    ));

    // Wall 2: `LMNK` container carrying `CONTAINER_FLAG_LOCAL` disguised as `.bin` hard-rejected.
    let sec = SectionInput {
        kind: SECTION_KIND_TRACE_BANK,
        flags: 0,
        payload: b"local-trace-payload",
    };
    let local_container = seal_container_sections_with_hash(
        HashAlgorithm::Sha256,
        CONTAINER_FLAG_SNAPSHOT | CONTAINER_FLAG_LOCAL,
        0x1122_3344,
        WallClockSec::new(1_700_000_000),
        &[sec],
        None,
    )
    .expect("seal local container");
    assert!(matches!(
        builder.add_entry("assets/disguised.bin", local_container, true),
        Err(LmnkPackageError::LocalContamination(_))
    ));

    // Wall 3a: `.lmnk` entry carrying `local_only = true` hard-rejected.
    let local_spec = b"space s { local_only = true }".to_vec();
    assert!(matches!(
        builder.add_entry("source.lmnk", local_spec, false),
        Err(LmnkPackageError::LocalContamination(_))
    ));

    // Wall 3b: `.lmnk` entry carrying `restrict = ephemeral` hard-rejected.
    let ephemeral_spec = b"space s { restrict = ephemeral }".to_vec();
    assert!(matches!(
        builder.add_entry("source.lmnk", ephemeral_spec, false),
        Err(LmnkPackageError::EphemeralPersistenceDenied(_))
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
    let clean_spec = "space root { role = anchor allow_bypass = true }";
    let pkg_bytes = pack_lmnk_to_lmnkp(clean_spec, None, false, HashAlgorithm::Blake3, Some(&kp))
        .expect("pack clean");
    fs::write(&pkg_path, &pkg_bytes).expect("write pkg");
    let loaded = LmnkPackageOwned::load_from_path(&pkg_path).expect("load from path");
    let rep = loaded
        .verify_integrity(&IntegrityPolicy::RequireSignature(kp.verifying_key()))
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
        let (_doc, _bp, atlas_full) = compile_lmnk_source_to_atlas(
            &src,
            LMNKP_ENTRY_SOURCE,
            default_host_bounds(),
            default_host_resonance(),
        )
        .unwrap_or_else(|e| panic!("failed to compile {}: {e}", path.display()));

        for algo in [HashAlgorithm::Sha256, HashAlgorithm::Blake3] {
            let pkg = pack_lmnk_to_lmnkp(&src, None, true, algo, Some(&kp))
                .unwrap_or_else(|e| panic!("failed to pack {} ({algo}): {e}", path.display()));
            let verified = verify_lmnkp(pkg, &policy)
                .unwrap_or_else(|e| panic!("failed to verify {} ({algo}): {e}", path.display()));
            let (_bp_p, atlas_p) = verified
                .rebuild_atlas(default_host_bounds(), default_host_resonance())
                .expect("rebuild example atlas");
            assert_eq!(
                atlas_p.public_base_crc32(),
                atlas_full.public_base_crc32(),
                "public_base_crc32 mismatch on {}",
                path.display()
            );
        }
    }
}

#[test]
fn lmnkp_wall2_rejects_portable_container_with_smuggled_trailing_bytes() {
    let portable_container = seal_container_sections(
        CONTAINER_FLAG_PORTABLE_PACKAGE | CONTAINER_FLAG_IMMUTABLE,
        0x1122_3344,
        WallClockSec::new(1_700_000_000),
        &[SectionInput {
            kind: SECTION_KIND_TRACE_BANK,
            flags: 0,
            payload: b"portable-asset",
        }],
        None,
    )
    .expect("seal portable container");
    let local_container = seal_container_sections(
        CONTAINER_FLAG_LOCAL | CONTAINER_FLAG_SNAPSHOT,
        0x1122_3344,
        WallClockSec::new(1_700_000_000),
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
        .add_manifest_json(r#"{"version":"0.7.0"}"#.to_string())
        .unwrap();
    builder
        .add_source_lmnk(b"space root {}\n".to_vec())
        .unwrap();
    let err = builder
        .add_entry("resources/smuggled.bin", smuggled, true)
        .unwrap_err();
    assert!(
        matches!(err, LmnkPackageError::MalformedArchive(_)),
        "expected Wall 2 to reject smuggled trailing bytes, got {err:?}"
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
    assert!(
        matches!(err, LmnkPackageError::LimitExceeded(_)),
        "expected cumulative LimitExceeded, got {err:?}"
    );

    // Reusing the same name `b.bin` with a small payload succeeds, proving builder state stayed
    // unpolluted after the rejected call.
    builder
        .add_entry("b.bin", vec![0x33u8; 128], false)
        .expect("builder state must remain unpolluted after LimitExceeded");
    let raw = builder.build().expect("build within 64 MiB");
    let pkg = liminika_store::LmnkPackageOwned::from_bytes(raw).expect("parse built package");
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
    assert!(liminika_store::LmnkPackageOwned::from_bytes(baseline.clone()).is_ok());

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
        let err = liminika_store::LmnkPackageOwned::from_bytes(mutated).unwrap_err();
        assert!(
            matches!(err, LmnkPackageError::UnsupportedFeature(_)),
            "expected UnsupportedFeature for flag bit 0x{bad_bit:04x}, got {err:?}"
        );
    }

    // LFH/CD mismatch between valid UTF-8 flag (0x0800) and cleared flag (0x0000) is rejected.
    let mut mismatch = baseline;
    mismatch[6..8].copy_from_slice(&0x0000u16.to_le_bytes());
    let err = liminika_store::LmnkPackageOwned::from_bytes(mismatch).unwrap_err();
    assert!(
        matches!(err, LmnkPackageError::HeaderMismatch(_)),
        "expected HeaderMismatch on LFH/CD flag disagreement, got {err:?}"
    );

    // Non-ASCII UTF-8 entry name with UTF-8 flag cleared (0x0000) in both CD and LFH is rejected.
    let mut non_ascii_builder = LmnkPackageBuilder::new();
    non_ascii_builder
        .add_entry("cafe\u{0301}.txt", b"ok".to_vec(), false)
        .expect("add non-ASCII UTF-8 entry");
    let mut non_ascii_raw = non_ascii_builder.build().expect("build non-ASCII archive");
    let na_cd_pos = non_ascii_raw
        .windows(4)
        .position(|w| w == cd_sig)
        .expect("locate non-ASCII CD header");
    non_ascii_raw[6..8].copy_from_slice(&0x0000u16.to_le_bytes());
    non_ascii_raw[na_cd_pos + 8..na_cd_pos + 10].copy_from_slice(&0x0000u16.to_le_bytes());
    let err = liminika_store::LmnkPackageOwned::from_bytes(non_ascii_raw).unwrap_err();
    assert!(
        matches!(err, LmnkPackageError::UnsupportedFeature(_)),
        "expected UnsupportedFeature when non-ASCII name lacks UTF-8 flag, got {err:?}"
    );
}
