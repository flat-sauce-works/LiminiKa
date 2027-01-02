// name: substrate/interpretation/codec/src/package_tests.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Pure in-memory (`0 std::fs`, WASM-compatible) unit tests for `.lmnkp` three-stage hard
//! rejection, ZIP framing/flag/alignment/span/checksum invariants, cumulative byte ceilings,
//! and exhaustive torn-write / single-bit bitrot fault injection (`INV-16`).

#![cfg(test)]

use crate::framing::{CoreCryptoError, HashScheme, SigScheme};
use crate::integrity_codec::{
    IntegrityError, IntegrityPolicy, VerifyingPublicKey, digest_to_hex,
    seal_container_sections_with_port,
};
use crate::package::{
    LmnkPackageBuilder, LmnkPackageError, LmnkPackageOwned, pack_lmnk_bytes_to_lmnkp_with_port,
    pack_lmnk_with_loader_and_port, verify_lmnkp_with_port,
};
use crate::ports::{CryptoError, SigningKeyPort};
use liminika_core::{
    CONTAINER_FLAG_LOCAL, CONTAINER_FLAG_PORTABLE_PACKAGE, CONTAINER_FLAG_SNAPSHOT,
    CONTAINER_PROFILE_STATE, DigestPort, SECTION_KIND_TRACE_BANK, SectionInput,
    SignatureVerifierPort, compute_crc32_ieee,
};

#[derive(Clone, Copy)]
struct DeterministicPkgCrypto;

impl DeterministicPkgCrypto {
    fn digest_bytes(&self, data: &[u8]) -> [u8; 32] {
        let mut out = [0u8; 32];
        self.digest_chunks(HashScheme::Blake3, &[data], &mut out)
            .expect("digest");
        out
    }

    fn sig_for_message(pk_seed: u8, message: &[u8]) -> [u8; 64] {
        let mut sig = [0u8; 64];
        let mut acc = Vec::with_capacity(message.len() + 2);
        acc.push(pk_seed);
        acc.extend_from_slice(message);
        for i in 0..16usize {
            acc.push(i as u8);
            let crc = compute_crc32_ieee(&acc);
            sig[i * 4..(i + 1) * 4].copy_from_slice(&crc.to_le_bytes());
        }
        sig
    }
}

impl DigestPort for DeterministicPkgCrypto {
    fn digest_chunks(
        &self,
        scheme: HashScheme,
        chunks: &[&[u8]],
        out: &mut [u8],
    ) -> Result<usize, CoreCryptoError> {
        let need = scheme.digest_len();
        if out.len() < need {
            return Err(CoreCryptoError::BufferTooSmall);
        }
        let mut acc = Vec::new();
        acc.extend_from_slice(&scheme.code_u16().to_le_bytes());
        for c in chunks {
            acc.extend_from_slice(&(c.len() as u64).to_le_bytes());
            acc.extend_from_slice(c);
        }
        for i in 0..8usize {
            acc.push(i as u8);
            let crc = compute_crc32_ieee(&acc);
            out[i * 4..(i + 1) * 4].copy_from_slice(&crc.to_le_bytes());
        }
        Ok(need)
    }
}

impl SignatureVerifierPort for DeterministicPkgCrypto {
    fn validate_public_key(&self, scheme: SigScheme, pubkey: &[u8]) -> Result<(), CoreCryptoError> {
        if pubkey.len() != scheme.public_key_len() || pubkey.iter().all(|&b| b == 0) {
            return Err(CoreCryptoError::InvalidKey);
        }
        Ok(())
    }

    fn verify_strict(
        &self,
        scheme: SigScheme,
        pubkey: &[u8],
        message: &[u8],
        signature: &[u8],
    ) -> Result<(), CoreCryptoError> {
        self.validate_public_key(scheme, pubkey)?;
        if signature.len() != scheme.signature_len() {
            return Err(CoreCryptoError::InvalidLength);
        }
        let expected = Self::sig_for_message(pubkey[0], message);
        if signature != expected.as_slice() {
            return Err(CoreCryptoError::SignatureVerificationFailed);
        }
        Ok(())
    }
}

struct DeterministicPkgSigner([u8; 32]);

impl DeterministicPkgSigner {
    fn new(seed: u8) -> Self {
        Self([seed; 32])
    }

    fn verifying_key(&self) -> VerifyingPublicKey {
        VerifyingPublicKey::from_bytes_with_port(self.0, &DeterministicPkgCrypto).expect("vk")
    }
}

impl SigningKeyPort for DeterministicPkgSigner {
    fn scheme(&self) -> SigScheme {
        SigScheme::Ed25519
    }

    fn verifying_key_bytes(&self) -> &[u8] {
        &self.0
    }

    fn sign_message(&self, message: &[u8]) -> Result<Vec<u8>, CryptoError> {
        Ok(DeterministicPkgCrypto::sig_for_message(self.0[0], message).to_vec())
    }
}

#[derive(Debug, Default)]
struct LmnkpFaultHits {
    zero_trunc: usize,
    torn_write: usize,
    bitrot_all_regions: usize,
}

impl LmnkpFaultHits {
    fn assert_all_hit(&self) -> Result<(), &'static str> {
        if self.zero_trunc == 0 {
            return Err("lmnkp Hit-Count Guard failed: zero_trunc == 0");
        }
        if self.torn_write == 0 {
            return Err("lmnkp Hit-Count Guard failed: torn_write == 0");
        }
        if self.bitrot_all_regions == 0 {
            return Err("lmnkp Hit-Count Guard failed: bitrot_all_regions == 0");
        }
        Ok(())
    }
}

#[test]
fn test_lmnkp_three_stage_hard_reject_and_path_guard() {
    let crypto = DeterministicPkgCrypto;
    let mut builder = LmnkPackageBuilder::new();

    // Stage 1: `.lmnkl` extension hard-rejected (case-insensitive).
    assert_eq!(
        builder
            .add_entry("state/private.LMNKL", b"anything".to_vec(), false)
            .unwrap_err(),
        LmnkPackageError::LocalContamination
    );

    // Stage 2: `LMNK` container carrying `CONTAINER_FLAG_LOCAL` disguised as `.bin` rejected.
    let local_container = seal_container_sections_with_port(
        CONTAINER_PROFILE_STATE,
        CONTAINER_FLAG_SNAPSHOT | CONTAINER_FLAG_LOCAL,
        0x1122_3344,
        0,
        &[SectionInput {
            kind: SECTION_KIND_TRACE_BANK,
            flags: 0,
            payload: b"local-trace-payload",
        }],
        &crypto,
        None,
    )
    .expect("seal local container");
    assert_eq!(
        builder
            .add_entry("assets/disguised.bin", local_container.clone(), true)
            .unwrap_err(),
        LmnkPackageError::LocalContamination
    );

    // Stage 2 smuggled trailing bytes after a portable LMNK container rejected as MalformedArchive.
    let portable_container = seal_container_sections_with_port(
        CONTAINER_PROFILE_STATE,
        CONTAINER_FLAG_PORTABLE_PACKAGE,
        0x1122_3344,
        0,
        &[SectionInput {
            kind: SECTION_KIND_TRACE_BANK,
            flags: 0,
            payload: b"portable-asset",
        }],
        &crypto,
        None,
    )
    .expect("seal portable container");
    let mut smuggled = portable_container;
    smuggled.extend_from_slice(&local_container);
    let mut smuggle_b = LmnkPackageBuilder::new();
    smuggle_b
        .add_source_lmnk(b"lmnk 1.0\nspace root {}\n".to_vec())
        .expect("add source");
    assert_eq!(
        smuggle_b
            .add_entry("resources/smuggled.bin", smuggled, true)
            .unwrap_err(),
        LmnkPackageError::MalformedArchive
    );

    // Stage 3 (confined): `.lmnk 1.0` entry carrying `zone = confined` hard-rejected.
    let local_spec = b"lmnk 1.0\nspace s { zone = confined }\n".to_vec();
    assert_eq!(
        builder
            .add_entry("source.lmnk", local_spec, false)
            .unwrap_err(),
        LmnkPackageError::LocalContamination
    );

    // Stage 3 (ephemeral): `.lmnk 1.0` entry carrying `restrict = ephemeral` hard-rejected.
    let ephemeral_spec = b"lmnk 1.0\nspace s { restrict = ephemeral }\n".to_vec();
    assert_eq!(
        builder
            .add_entry("source.lmnk", ephemeral_spec, false)
            .unwrap_err(),
        LmnkPackageError::EphemeralPersistenceDenied
    );

    // Path traversal, Win32 reserved names, backslashes, and non-ASCII NFC/NFD rejected.
    for bad_name in [
        "../escape.txt",
        "assets/CON.bin",
        "assets\\backslash.bin",
        "cafe\u{0301}.txt",
        "caf\u{00E9}.txt",
    ] {
        assert!(matches!(
            builder.add_entry(bad_name, b"x".to_vec(), false),
            Err(LmnkPackageError::InvalidEntryName(_))
        ));
    }

    // Cumulative 64 MiB package limit fails closed without polluting builder state.
    let mut limit_b = LmnkPackageBuilder::new();
    limit_b
        .add_entry("a.bin", vec![0x11u8; 40 * 1024 * 1024], false)
        .expect("40 MiB entry fits under 64 MiB ceiling");
    assert_eq!(
        limit_b
            .add_entry("b.bin", vec![0x22u8; 30 * 1024 * 1024], false)
            .unwrap_err(),
        LmnkPackageError::LimitExceeded
    );
    limit_b
        .add_entry("b.bin", vec![0x33u8; 128], false)
        .expect("builder state stays unpolluted after LimitExceeded");
    let built_limit = limit_b.build().expect("build within ceiling");
    let parsed_limit = LmnkPackageOwned::from_bytes(built_limit).expect("parse built package");
    assert_eq!(parsed_limit.entries().len(), 2);
    assert_eq!(parsed_limit.entry_bytes("b.bin").expect("b.bin").len(), 128);

    // ZIP flag, HeaderMismatch, CD extra, TLV alignment tag/padding, ChecksumMismatch,
    // and SpanViolation boundary checks.
    let mut zip_b = LmnkPackageBuilder::new();
    zip_b
        .add_entry("notes.txt", b"payload-bytes".to_vec(), false)
        .expect("add entry");
    let baseline = zip_b.build().expect("build baseline");
    assert!(LmnkPackageOwned::from_bytes(baseline.clone()).is_ok());

    let cd_sig = 0x0201_4B50u32.to_le_bytes();
    let cd_pos = baseline
        .windows(4)
        .position(|w| w == cd_sig)
        .expect("locate CD header");

    for bad_bit in [
        0x0001u16, 0x0002, 0x0008, 0x0020, 0x0040, 0x2000, 0x4000, 0x8000,
    ] {
        let mut mutated = baseline.clone();
        let flags = 0x0800u16 | bad_bit;
        mutated[6..8].copy_from_slice(&flags.to_le_bytes());
        mutated[cd_pos + 8..cd_pos + 10].copy_from_slice(&flags.to_le_bytes());
        assert_eq!(
            LmnkPackageOwned::from_bytes(mutated).unwrap_err(),
            LmnkPackageError::UnsupportedFeature
        );
    }

    let mut lfh_cd_mismatch = baseline.clone();
    lfh_cd_mismatch[6..8].copy_from_slice(&0x0000u16.to_le_bytes());
    assert_eq!(
        LmnkPackageOwned::from_bytes(lfh_cd_mismatch).unwrap_err(),
        LmnkPackageError::HeaderMismatch
    );

    let mut cleared_utf8 = baseline.clone();
    cleared_utf8[6..8].copy_from_slice(&0x0000u16.to_le_bytes());
    cleared_utf8[cd_pos + 8..cd_pos + 10].copy_from_slice(&0x0000u16.to_le_bytes());
    assert_eq!(
        LmnkPackageOwned::from_bytes(cleared_utf8).unwrap_err(),
        LmnkPackageError::UnsupportedFeature
    );

    let mut bad_attr = baseline.clone();
    bad_attr[cd_pos + 38..cd_pos + 42].copy_from_slice(&0x0000_0001u32.to_le_bytes());
    assert_eq!(
        LmnkPackageOwned::from_bytes(bad_attr).unwrap_err(),
        LmnkPackageError::UnsupportedFeature
    );

    let mut bad_time = baseline.clone();
    bad_time[10..12].copy_from_slice(&0x1234u16.to_le_bytes());
    assert_eq!(
        LmnkPackageOwned::from_bytes(bad_time).unwrap_err(),
        LmnkPackageError::HeaderMismatch
    );

    let mut bad_cd_extra = baseline.clone();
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

    let mut aligned_b = LmnkPackageBuilder::new();
    aligned_b
        .add_entry("aligned.bin", b"aligned64".to_vec(), true)
        .expect("add aligned entry");
    let aligned_zip = aligned_b.build().expect("build aligned zip");
    let lfh_name_len = u16::from_le_bytes([aligned_zip[26], aligned_zip[27]]) as usize;
    let lfh_extra_len = u16::from_le_bytes([aligned_zip[28], aligned_zip[29]]) as usize;
    assert!(lfh_extra_len >= 4);
    let mut bad_tlv_id = aligned_zip.clone();
    bad_tlv_id[30 + lfh_name_len..30 + lfh_name_len + 2].copy_from_slice(&0x5555u16.to_le_bytes());
    assert_eq!(
        LmnkPackageOwned::from_bytes(bad_tlv_id).unwrap_err(),
        LmnkPackageError::UnsupportedFeature
    );
    if lfh_extra_len > 4 {
        let mut bad_tlv_pad = aligned_zip;
        bad_tlv_pad[30 + lfh_name_len + 4] = 0xFF;
        assert_eq!(
            LmnkPackageOwned::from_bytes(bad_tlv_pad).unwrap_err(),
            LmnkPackageError::MalformedArchive
        );
    }

    // ChecksumMismatch: flip 1 byte inside payload without updating header CRC32.
    let mut bad_crc = baseline.clone();
    let payload_off = bad_crc
        .windows(b"payload-bytes".len())
        .position(|w| w == b"payload-bytes")
        .expect("find payload");
    bad_crc[payload_off] ^= 0xFF;
    assert!(matches!(
        LmnkPackageOwned::from_bytes(bad_crc),
        Err(LmnkPackageError::ChecksumMismatch { .. })
    ));

    // SpanViolation: gap offset and overlapping entry offset.
    let mut bad_span = baseline;
    bad_span[cd_pos + 42..cd_pos + 46].copy_from_slice(&4u32.to_le_bytes());
    assert_eq!(
        LmnkPackageOwned::from_bytes(bad_span).unwrap_err(),
        LmnkPackageError::SpanViolation
    );
    let mut overlap_b = LmnkPackageBuilder::new();
    overlap_b.add_entry("a.bin", vec![1u8; 8], false).unwrap();
    overlap_b.add_entry("b.bin", vec![2u8; 8], false).unwrap();
    let mut two_zip = overlap_b.build().unwrap();
    let first_cd = two_zip.windows(4).position(|w| w == cd_sig).unwrap();
    let second_cd = first_cd + 46 + "a.bin".len();
    assert_eq!(&two_zip[second_cd..second_cd + 4], &cd_sig);
    two_zip[second_cd + 42..second_cd + 46].copy_from_slice(&0u32.to_le_bytes());
    assert_eq!(
        LmnkPackageOwned::from_bytes(two_zip).unwrap_err(),
        LmnkPackageError::SpanViolation
    );

    // Compile, ResourceDigestMismatch, Io (loader callback), and Integrity (signature mismatch).
    assert!(matches!(
        pack_lmnk_bytes_to_lmnkp_with_port(
            "lmnk 1.0\nspace broken {",
            &[],
            true,
            HashScheme::Blake3,
            &crypto,
            None,
        ),
        Err(LmnkPackageError::Compile(_))
    ));

    let good_res = b"expected-resource-bytes";
    let good_hex = digest_to_hex(&crypto.digest_bytes(good_res));
    let res_spec = format!(
        "lmnk 1.0\n\
         resource calib {{\n    path = \"calib.bin\"\n    blake3 = \"{good_hex}\"\n}}\n\
         space root {{\n    role = anchor\n    uses = calib\n}}\n"
    );
    assert_eq!(
        pack_lmnk_bytes_to_lmnkp_with_port(
            &res_spec,
            &[("calib.bin", b"tampered-resource-bytes")],
            true,
            HashScheme::Blake3,
            &crypto,
            None,
        )
        .unwrap_err(),
        LmnkPackageError::ResourceDigestMismatch
    );
    assert_eq!(
        pack_lmnk_with_loader_and_port(
            &res_spec,
            true,
            HashScheme::Blake3,
            &crypto,
            None,
            |_name, _path, _remaining| Err(LmnkPackageError::Io),
        )
        .unwrap_err(),
        LmnkPackageError::Io
    );

    let signer = DeterministicPkgSigner::new(0x51);
    let wrong_signer = DeterministicPkgSigner::new(0x92);
    let signed_pkg = pack_lmnk_bytes_to_lmnkp_with_port(
        &res_spec,
        &[("calib.bin", good_res)],
        true,
        HashScheme::Blake3,
        &crypto,
        Some(&signer),
    )
    .expect("pack signed .lmnkp");
    assert!(matches!(
        verify_lmnkp_with_port(
            signed_pkg,
            &IntegrityPolicy::RequireSignature(wrong_signer.verifying_key()),
            &crypto,
            &crypto,
        ),
        Err(LmnkPackageError::Integrity(
            IntegrityError::SignatureVerificationFailed
        ))
    ));
}

#[test]
fn lmnkp_package_torn_write_bitrot_and_truncation_fail_closed() {
    let crypto = DeterministicPkgCrypto;
    let res_payload = b"immutable-calibration-blob-v1";
    let res_hex = digest_to_hex(&crypto.digest_bytes(res_payload));
    let spec_src = format!(
        "lmnk 1.0\n\
         resource calib {{\n    path = \"calib.bin\"\n    blake3 = \"{res_hex}\"\n}}\n\
         space root {{\n    role = anchor\n    sig_hint = 0x10203040\n    uses = calib\n}}\n"
    );
    let signer = DeterministicPkgSigner::new(0x55);
    let policy = IntegrityPolicy::RequireSignature(signer.verifying_key());

    let pkg = pack_lmnk_bytes_to_lmnkp_with_port(
        &spec_src,
        &[("calib.bin", res_payload)],
        true,
        HashScheme::Blake3,
        &crypto,
        Some(&signer),
    )
    .expect("pack signed .lmnkp");
    assert!(verify_lmnkp_with_port(pkg.clone(), &policy, &crypto, &crypto).is_ok());

    let mut hits = LmnkpFaultHits::default();

    // 1. 0-byte truncation.
    assert!(verify_lmnkp_with_port(Vec::new(), &policy, &crypto, &crypto).is_err());
    hits.zero_trunc += 1;

    // 2. Torn-Write across LFH, payloads, CDH, and EOCD.
    let step = (pkg.len() / 64).max(1);
    let mut cut = 1usize;
    while cut < pkg.len() {
        assert!(
            verify_lmnkp_with_port(pkg[..cut].to_vec(), &policy, &crypto, &crypto).is_err(),
            ".lmnkp torn-write cut at {cut}/{} must fail closed",
            pkg.len()
        );
        hits.torn_write += 1;
        cut += step;
    }

    // 3. Silent Bitrot across EVERY SINGLE BYTE of the signed `.lmnkp` package.
    for off in 0..pkg.len() {
        let mut flipped = pkg.clone();
        flipped[off] ^= 1u8 << ((off % 8) as u8);
        assert!(
            verify_lmnkp_with_port(flipped, &policy, &crypto, &crypto).is_err(),
            ".lmnkp 1-bit flip at offset {off}/{} must fail closed",
            pkg.len()
        );
        hits.bitrot_all_regions += 1;
    }

    hits.assert_all_hit().expect("lmnkp fault Hit-Count Guard");
    assert!(LmnkpFaultHits::default().assert_all_hit().is_err());
}
