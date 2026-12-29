// name: adapters/llm/src/calibration_io.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Binary `.lmnkc` container encode/decode and `Lv.2` cryptographic tamper-evidence verification
//! for [`CalibrationProfile`] (`0` external deps, `0` `liminika-codec` dep, WASM-compatible).

use liminika_core::{
    CANONICAL_SIG_TRANSCRIPT_MAX_BYTES, CONTAINER_DOMAIN_TAG_CORE, CONTAINER_FLAG_COMPILED_CACHE,
    CONTAINER_FLAG_LOCAL, CONTAINER_FLAG_PORTABLE_PACKAGE, CONTAINER_FLAG_SNAPSHOT,
    CONTAINER_FORMAT_VERSION, CONTAINER_PROFILE_CACHE, CONTAINER_RESERVED_LEN, CONTAINER_SIGNATURE,
    ContainerHeader, ContainerView, CoreCryptoError, DigestPort, HASH_SCHEME_BLAKE3, HashScheme,
    MAX_HASH_BYTES, MAX_PUBLIC_KEY_BYTES, MAX_SIGNATURE_BYTES, SECTION_KIND_CONTENT_HASH,
    SECTION_KIND_SIGNATURE, SECTION_NS_SECURITY_MIN, SIG_SCHEME_ED25519, SectionInput, SigScheme,
    SignatureVerifierPort, VECTOR_LEN, digest_canonical_container,
    digest_canonical_container_parts, encode_canonical_sig_transcript, encode_container,
    required_container_len,
};
use liminika_liminal::{MAX_LANES, Unclassified};
use liminika_projection::{
    BasePriorProfile, NullCalibrationEnvelope, SIMHASH_BITS, SigMatchPolicy, SimHashMode,
    SimHashProjection,
};

use crate::calibration::{
    CALIBRATION_SCHEMA_VERSION, CalibrationError, CalibrationFingerprint, CalibrationProfile,
    SECTION_CALIBRATION_ENVELOPE, SECTION_CALIBRATION_META, SECTION_CALIBRATION_PRIOR,
    SECTION_CALIBRATION_REFS, SECTION_CALIBRATION_SIMHASH, SECTION_CALIBRATION_STEER,
};

/// Caller-enforced cryptographic verification policy for `.lmnkc` containers using strictly `Lv.2`
/// `liminika_core` ports (`0` `liminika-codec` dependency, `--no-default-features` WASM clean).
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CalibrationIntegrityPolicy<'a> {
    /// Permits unsigned `.lmnkc` caches while verifying any `0xFF01` digest present and failing
    /// closed on tampered or standalone `0xFF02` security sections.
    AllowUnsigned,
    /// Requires a verified `0xFF01` canonical `LMNK-V1-HASH` digest.
    RequireContentHash,
    /// Requires both a verified `0xFF01` digest and a strictly verified `0xFF02` signature bound
    /// to `(scheme, public_key)`.
    RequireSignature {
        /// Pinned signature scheme identifier.
        scheme: SigScheme,
        /// Raw verifying public key bytes validated through [`SignatureVerifierPort`].
        public_key: &'a [u8],
    },
}

const CRYPTO_FRAME_HDR_BYTES: usize = 8;
const CRYPTO_FRAME_VERSION_V1: u8 = 1;

fn ct_eq_slice(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= core::hint::black_box(x ^ y);
    }
    core::hint::black_box(diff) == 0
}

pub(crate) fn encode_v1_crypto_frame(scheme_id: u8, payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(CRYPTO_FRAME_HDR_BYTES + payload.len());
    out.push(CRYPTO_FRAME_VERSION_V1);
    out.push(scheme_id);
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    out.extend_from_slice(payload);
    out
}

fn parse_hash_frame(raw: &[u8]) -> Result<(HashScheme, &[u8]), CalibrationError> {
    if raw.len() < CRYPTO_FRAME_HDR_BYTES || raw.len() > CRYPTO_FRAME_HDR_BYTES + MAX_HASH_BYTES {
        return Err(CalibrationError::Malformed);
    }
    let ver = raw[0];
    let scheme_id = raw[1];
    let reserved = u16::from_le_bytes([raw[2], raw[3]]);
    let payload_len = u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]) as usize;
    if ver != CRYPTO_FRAME_VERSION_V1
        || reserved != 0
        || scheme_id < HASH_SCHEME_BLAKE3
        || payload_len == 0
        || payload_len > MAX_HASH_BYTES
        || CRYPTO_FRAME_HDR_BYTES.checked_add(payload_len) != Some(raw.len())
    {
        return Err(CalibrationError::Malformed);
    }
    let Some(scheme) = HashScheme::from_code(scheme_id) else {
        return Err(CalibrationError::UnsupportedCryptoScheme(scheme_id));
    };
    if payload_len != scheme.digest_len() {
        return Err(CalibrationError::Malformed);
    }
    Ok((scheme, &raw[CRYPTO_FRAME_HDR_BYTES..]))
}

fn parse_sig_frame(
    raw: &[u8],
    pinned_scheme: Option<SigScheme>,
) -> Result<(SigScheme, &[u8]), CalibrationError> {
    if raw.len() < CRYPTO_FRAME_HDR_BYTES
        || raw.len() > CRYPTO_FRAME_HDR_BYTES + MAX_SIGNATURE_BYTES
    {
        return Err(CalibrationError::Malformed);
    }
    let ver = raw[0];
    let scheme_id = raw[1];
    let reserved = u16::from_le_bytes([raw[2], raw[3]]);
    let payload_len = u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]) as usize;
    if ver != CRYPTO_FRAME_VERSION_V1
        || reserved != 0
        || scheme_id < SIG_SCHEME_ED25519
        || payload_len == 0
        || payload_len > MAX_SIGNATURE_BYTES
        || CRYPTO_FRAME_HDR_BYTES.checked_add(payload_len) != Some(raw.len())
    {
        return Err(CalibrationError::Malformed);
    }
    if let Some(expected) = pinned_scheme
        && scheme_id != expected.code()
    {
        return Err(CalibrationError::Malformed);
    }
    let Some(scheme) = SigScheme::from_code(scheme_id) else {
        return Err(CalibrationError::UnsupportedCryptoScheme(scheme_id));
    };
    if payload_len != scheme.signature_len() {
        return Err(CalibrationError::Malformed);
    }
    Ok((scheme, &raw[CRYPTO_FRAME_HDR_BYTES..]))
}

fn verify_calibration_view_security(
    view: &ContainerView<'_>,
    policy: CalibrationIntegrityPolicy<'_>,
    digest_port: &dyn DigestPort,
    sig_port: Option<&dyn SignatureVerifierPort>,
) -> Result<(), CalibrationError> {
    let mut raw_hash: Option<&[u8]> = None;
    let mut raw_sig: Option<&[u8]> = None;

    for idx in 0..view.section_count() {
        let (entry, payload) = view.section_at(idx).ok_or(CalibrationError::Malformed)?;
        if entry.kind == SECTION_KIND_CONTENT_HASH {
            if entry.flags != 0 || raw_hash.is_some() {
                return Err(CalibrationError::Malformed);
            }
            raw_hash = Some(payload);
        } else if entry.kind == SECTION_KIND_SIGNATURE {
            if entry.flags != 0 || raw_sig.is_some() {
                return Err(CalibrationError::Malformed);
            }
            raw_sig = Some(payload);
        } else if entry.kind >= SECTION_NS_SECURITY_MIN {
            return Err(CalibrationError::Malformed);
        }
    }

    if raw_sig.is_some() && raw_hash.is_none() {
        return Err(CalibrationError::SignatureWithoutContentHash);
    }

    let (hash_scheme, embedded_hash) = match raw_hash {
        Some(raw) => {
            let (scheme, digest) = parse_hash_frame(raw)?;
            (scheme, Some(digest))
        }
        None => (HashScheme::Blake3, None),
    };

    let pinned_sig_scheme = match policy {
        CalibrationIntegrityPolicy::RequireSignature { scheme, .. } => Some(scheme),
        CalibrationIntegrityPolicy::AllowUnsigned
        | CalibrationIntegrityPolicy::RequireContentHash => None,
    };
    let embedded_sig = match raw_sig {
        Some(raw) => Some(parse_sig_frame(raw, pinned_sig_scheme)?),
        None => None,
    };

    if let Some(emb_digest) = embedded_hash {
        let mut computed = [0u8; MAX_HASH_BYTES];
        let written = digest_canonical_container(view, hash_scheme, digest_port, &mut computed)?;
        if !ct_eq_slice(emb_digest, &computed[..written]) {
            return Err(CalibrationError::ContentHashMismatch);
        }

        if let CalibrationIntegrityPolicy::RequireSignature { scheme, public_key } = policy {
            let verifier = sig_port.ok_or(CalibrationError::InvalidKey)?;
            if public_key.len() > MAX_PUBLIC_KEY_BYTES {
                return Err(CalibrationError::InvalidKey);
            }
            verifier
                .validate_public_key(scheme, public_key)
                .map_err(|_| CalibrationError::InvalidKey)?;
            let Some((sig_scheme, sig_bytes)) = embedded_sig else {
                return Err(CalibrationError::PolicyRequirementUnmet);
            };
            if sig_scheme != scheme {
                return Err(CalibrationError::Malformed);
            }
            let mut msg = [0u8; CANONICAL_SIG_TRANSCRIPT_MAX_BYTES];
            let msg_len = encode_canonical_sig_transcript(
                view.header(),
                hash_scheme,
                sig_scheme,
                &computed[..written],
                &mut msg,
            )?;
            verifier.verify_strict(sig_scheme, public_key, &msg[..msg_len], sig_bytes)?;
        }
        Ok(())
    } else {
        match policy {
            CalibrationIntegrityPolicy::AllowUnsigned => Ok(()),
            CalibrationIntegrityPolicy::RequireContentHash
            | CalibrationIntegrityPolicy::RequireSignature { .. } => {
                Err(CalibrationError::PolicyRequirementUnmet)
            }
        }
    }
}

pub(crate) struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    pub(crate) fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    pub(crate) fn take(&mut self, n: usize) -> Result<&'a [u8], CalibrationError> {
        let end = self.pos.checked_add(n).ok_or(CalibrationError::Malformed)?;
        let s = self
            .buf
            .get(self.pos..end)
            .ok_or(CalibrationError::Malformed)?;
        self.pos = end;
        Ok(s)
    }

    pub(crate) fn u16(&mut self) -> Result<u16, CalibrationError> {
        let mut a = [0u8; 2];
        a.copy_from_slice(self.take(2)?);
        Ok(u16::from_le_bytes(a))
    }

    pub(crate) fn u32(&mut self) -> Result<u32, CalibrationError> {
        let mut a = [0u8; 4];
        a.copy_from_slice(self.take(4)?);
        Ok(u32::from_le_bytes(a))
    }

    pub(crate) fn u64(&mut self) -> Result<u64, CalibrationError> {
        let mut a = [0u8; 8];
        a.copy_from_slice(self.take(8)?);
        Ok(u64::from_le_bytes(a))
    }

    fn f32(&mut self) -> Result<f32, CalibrationError> {
        let v = f32::from_bits(self.u32()?);
        if v.is_finite() {
            Ok(v)
        } else {
            Err(CalibrationError::NonFinite)
        }
    }

    fn f32_vec(&mut self, n: usize) -> Result<Vec<f32>, CalibrationError> {
        let bytes = self.take(n.checked_mul(4).ok_or(CalibrationError::Malformed)?)?;
        let mut out = Vec::with_capacity(n);
        for c in bytes.as_chunks::<4>().0 {
            let v = f32::from_le_bytes(*c);
            if !v.is_finite() {
                return Err(CalibrationError::NonFinite);
            }
            out.push(v);
        }
        Ok(out)
    }

    fn finished(&self) -> bool {
        self.pos == self.buf.len()
    }
}

fn push_f32_slice(out: &mut Vec<u8>, v: &[f32]) -> Result<(), CalibrationError> {
    for &x in v {
        if !x.is_finite() {
            return Err(CalibrationError::NonFinite);
        }
        out.extend_from_slice(&x.to_le_bytes());
    }
    Ok(())
}

fn push_f32(out: &mut Vec<u8>, x: f32) -> Result<(), CalibrationError> {
    push_f32_slice(out, &[x])
}

impl CalibrationProfile {
    fn encode_payload_sections(&self) -> Result<[Vec<u8>; 6], CalibrationError> {
        let dim = self.fingerprint.activation_dim as usize;
        if dim == 0
            || self.sig_policy.min_bands > 4
            || self.sig_policy.max_hamming > 32
            || self.base_prior.mean.len() != dim
            || self.base_prior.common_basis.iter().any(|b| b.len() != dim)
            || self.neutral_refs.iter().any(|r| r.len() != dim)
            || self.neutral_refs.is_empty()
            || self
                .lane_steering
                .iter()
                .any(|lane| lane.contains(&i8::MIN))
        {
            return Err(CalibrationError::Malformed);
        }
        if !self.steer_max_rad.is_finite() {
            return Err(CalibrationError::NonFinite);
        }
        if self.steer_max_rad < 0.0 {
            return Err(CalibrationError::Malformed);
        }

        let mut meta = Vec::new();
        self.fingerprint.write(&mut meta);
        meta.extend_from_slice(&self.layer_mask.to_le_bytes());
        meta.extend_from_slice(&self.simhash_seed.to_le_bytes());
        meta.extend_from_slice(&self.sig_policy.band_mask.to_le_bytes());
        meta.push(self.sig_policy.min_bands);
        meta.push(self.sig_policy.max_hamming);
        meta.extend_from_slice(&[0u8; 2]);
        push_f32(&mut meta, self.steer_max_rad)?;

        let mut prior = Vec::new();
        prior.extend_from_slice(&(self.base_prior.sample_count as u32).to_le_bytes());
        prior.extend_from_slice(&(self.base_prior.common_basis.len() as u32).to_le_bytes());
        push_f32_slice(&mut prior, &self.base_prior.mean)?;
        for b in &self.base_prior.common_basis {
            push_f32_slice(&mut prior, b)?;
        }

        let e = &self.envelope;
        let mut env = Vec::new();
        env.extend_from_slice(&(e.sample_count as u32).to_le_bytes());
        for v in [
            e.ood_coh_median,
            e.ood_coh_mad,
            e.calibrated_min_coherence,
            e.ood_unexp_median,
            e.ood_unexp_mad,
            e.calibrated_max_unexplained,
            e.guard_margin_median,
            e.guard_margin_mad,
            e.calibrated_max_guard_margin,
        ] {
            push_f32(&mut env, v)?;
        }

        let mut refs = Vec::new();
        refs.extend_from_slice(&(self.neutral_refs.len() as u32).to_le_bytes());
        for r in &self.neutral_refs {
            push_f32_slice(&mut refs, r)?;
        }

        let mut steer = Vec::with_capacity(MAX_LANES * VECTOR_LEN);
        for lane in &self.lane_steering {
            steer.extend(lane.iter().map(|&v| v as u8));
        }

        let mut simhash_sec = Vec::new();
        match &self.simhash_projection {
            SimHashProjection::RandomRademacher { seed } => {
                simhash_sec.push(SimHashMode::RandomRademacher as u8);
                simhash_sec.extend_from_slice(&[0u8; 3]);
                simhash_sec.extend_from_slice(&seed.to_le_bytes());
            }
            SimHashProjection::AlignedRademacher { packed_signs } => {
                if packed_signs.len() != dim {
                    return Err(CalibrationError::Malformed);
                }
                simhash_sec.push(SimHashMode::AlignedRademacher as u8);
                simhash_sec.extend_from_slice(&[0u8; 3]);
                simhash_sec.extend_from_slice(&(packed_signs.len() as u32).to_le_bytes());
                for &word in packed_signs {
                    simhash_sec.extend_from_slice(&word.to_le_bytes());
                }
            }
            SimHashProjection::ContinuousOrthogonal { axes } => {
                if axes.len() != SIMHASH_BITS || axes.iter().any(|a| a.len() != dim) {
                    return Err(CalibrationError::Malformed);
                }
                simhash_sec.push(SimHashMode::ContinuousOrthogonal as u8);
                simhash_sec.extend_from_slice(&[0u8; 3]);
                simhash_sec.extend_from_slice(&(axes.len() as u32).to_le_bytes());
                for axis in axes {
                    push_f32_slice(&mut simhash_sec, axis)?;
                }
            }
        }
        Ok([meta, prior, env, refs, steer, simhash_sec])
    }

    /// Encodes this artifact into an unsigned, CRC32-protected 64-byte-aligned `.lmnkc` container.
    ///
    /// # Errors
    /// Returns [`CalibrationError::NonFinite`] for non-finite floats, [`CalibrationError::Malformed`]
    /// for inconsistent dimensions, or a [`CalibrationError::Container`] framing fault.
    pub fn encode(&self) -> Result<Vec<u8>, CalibrationError> {
        let [meta, prior, env, refs, steer, simhash_sec] = self.encode_payload_sections()?;
        let sections = [
            SectionInput {
                kind: SECTION_CALIBRATION_META,
                flags: 0,
                payload: &meta,
            },
            SectionInput {
                kind: SECTION_CALIBRATION_PRIOR,
                flags: 0,
                payload: &prior,
            },
            SectionInput {
                kind: SECTION_CALIBRATION_ENVELOPE,
                flags: 0,
                payload: &env,
            },
            SectionInput {
                kind: SECTION_CALIBRATION_REFS,
                flags: 0,
                payload: &refs,
            },
            SectionInput {
                kind: SECTION_CALIBRATION_STEER,
                flags: 0,
                payload: &steer,
            },
            SectionInput {
                kind: SECTION_CALIBRATION_SIMHASH,
                flags: 0,
                payload: &simhash_sec,
            },
        ];
        let flags = CONTAINER_FLAG_COMPILED_CACHE | CONTAINER_FLAG_LOCAL;
        let total = required_container_len(&sections)?;
        let mut out = vec![0u8; total];
        let written = encode_container(
            CONTAINER_PROFILE_CACHE,
            flags,
            self.fingerprint.crc32(),
            CONTAINER_DOMAIN_TAG_CORE,
            &sections,
            &mut out,
        )?;
        out.truncate(written);
        Ok(out)
    }

    /// Encodes this artifact into a cryptographically sealed `.lmnkc` container carrying canonical
    /// `LMNK-V1-*` `0xFF01` content hash and optional `0xFF02` signature using strictly `Lv.2`
    /// [`DigestPort`] (zero `liminika-codec` dependency, `--no-default-features` WASM clean).
    ///
    /// # Errors
    /// Returns [`CalibrationError`] on invalid profile parameters, digest failure, or signing
    /// failure.
    pub fn encode_sealed<F>(
        &self,
        digest_port: &dyn DigestPort,
        signer: Option<(SigScheme, F)>,
    ) -> Result<Vec<u8>, CalibrationError>
    where
        F: FnOnce(&[u8]) -> Result<Vec<u8>, CoreCryptoError>,
    {
        let [meta, prior, env, refs, steer, simhash_sec] = self.encode_payload_sections()?;
        let base_sections = [
            SectionInput {
                kind: SECTION_CALIBRATION_META,
                flags: 0,
                payload: &meta,
            },
            SectionInput {
                kind: SECTION_CALIBRATION_PRIOR,
                flags: 0,
                payload: &prior,
            },
            SectionInput {
                kind: SECTION_CALIBRATION_ENVELOPE,
                flags: 0,
                payload: &env,
            },
            SectionInput {
                kind: SECTION_CALIBRATION_REFS,
                flags: 0,
                payload: &refs,
            },
            SectionInput {
                kind: SECTION_CALIBRATION_STEER,
                flags: 0,
                payload: &steer,
            },
            SectionInput {
                kind: SECTION_CALIBRATION_SIMHASH,
                flags: 0,
                payload: &simhash_sec,
            },
        ];
        let flags = CONTAINER_FLAG_COMPILED_CACHE | CONTAINER_FLAG_LOCAL;
        let topo_crc = self.fingerprint.crc32();
        let hash_scheme = HashScheme::Blake3;
        let pseudo_header = ContainerHeader {
            signature: CONTAINER_SIGNATURE,
            version: CONTAINER_FORMAT_VERSION,
            topology_crc32: topo_crc,
            container_flags: flags,
            total_size: 0,
            domain_tag: CONTAINER_DOMAIN_TAG_CORE,
            profile_kind: CONTAINER_PROFILE_CACHE,
            format_minor: 0,
            section_count: base_sections.len() as u16,
            header_reserved: 0,
            section_table_crc32: 0,
            reserved_future: [0; CONTAINER_RESERVED_LEN],
            header_crc32: 0,
        };
        let mut digest_buf = [0u8; MAX_HASH_BYTES];
        let digest_len = digest_canonical_container_parts(
            &pseudo_header,
            &base_sections,
            hash_scheme,
            digest_port,
            &mut digest_buf,
        )?;
        let digest = &digest_buf[..digest_len];
        let hash_env = encode_v1_crypto_frame(hash_scheme.code(), digest);

        let sig_env_opt = match signer {
            Some((sig_scheme, sign_fn)) => {
                let mut msg_buf = [0u8; CANONICAL_SIG_TRANSCRIPT_MAX_BYTES];
                let msg_len = encode_canonical_sig_transcript(
                    &pseudo_header,
                    hash_scheme,
                    sig_scheme,
                    digest,
                    &mut msg_buf,
                )?;
                let raw_sig = sign_fn(&msg_buf[..msg_len])?;
                if raw_sig.len() != sig_scheme.signature_len()
                    || raw_sig.len() > MAX_SIGNATURE_BYTES
                {
                    return Err(CalibrationError::Malformed);
                }
                Some(encode_v1_crypto_frame(sig_scheme.code(), &raw_sig))
            }
            None => None,
        };

        let mut all_sections = Vec::with_capacity(base_sections.len() + 2);
        all_sections.extend_from_slice(&base_sections);
        all_sections.push(SectionInput {
            kind: SECTION_KIND_CONTENT_HASH,
            flags: 0,
            payload: &hash_env,
        });
        if let Some(ref sig_env) = sig_env_opt {
            all_sections.push(SectionInput {
                kind: SECTION_KIND_SIGNATURE,
                flags: 0,
                payload: sig_env,
            });
        }
        let total = required_container_len(&all_sections)?;
        let mut out = vec![0u8; total];
        let written = encode_container(
            CONTAINER_PROFILE_CACHE,
            flags,
            topo_crc,
            CONTAINER_DOMAIN_TAG_CORE,
            &all_sections,
            &mut out,
        )?;
        out.truncate(written);
        Ok(out)
    }

    /// Decodes and validates an unsigned CRC32-only `.lmnkc` byte slice against `expected`.
    ///
    /// Fails closed with [`CalibrationError::IntegrityVerificationRequired`] if the container
    /// carries ANY security section (`>= 0xFF00`, such as `0xFF01` or `0xFF02`) so sealed
    /// `.lmnkc` caches can never silently bypass cryptographic verification; use
    /// [`Self::decode_verified`] for containers carrying integrity sections.
    ///
    /// # Errors
    /// Returns a [`CalibrationError`] on any container, security-section bypass, fingerprint,
    /// schema, size, or float fault.
    pub fn decode(
        bytes: &[u8],
        expected: &CalibrationFingerprint,
    ) -> Result<Self, CalibrationError> {
        let obs = ContainerView::parse_unclassified(Unclassified::new(bytes))?;
        let view = obs.into_inner();
        for idx in 0..view.section_count() {
            let (entry, _) = view.section_at(idx).ok_or(CalibrationError::Malformed)?;
            if entry.kind >= SECTION_NS_SECURITY_MIN {
                return Err(CalibrationError::IntegrityVerificationRequired);
            }
        }
        Self::decode_from_view(&view, expected)
    }

    /// Parses an untrusted `Unclassified<&[u8]>` `.lmnkc` container once, verifies its canonical
    /// `LMNK-V1-*` `0xFF01`/`0xFF02` security sections under `policy` via `Lv.2` [`DigestPort`]
    /// and optional [`SignatureVerifierPort`], and decodes the calibration profile fail-closed.
    ///
    /// # Errors
    /// Returns [`CalibrationError`] on container, cryptographic integrity, PQ scheme, policy,
    /// fingerprint, schema, or float faults.
    pub fn decode_verified(
        raw: Unclassified<&[u8]>,
        expected: &CalibrationFingerprint,
        policy: CalibrationIntegrityPolicy<'_>,
        digest_port: &dyn DigestPort,
        sig_port: Option<&dyn SignatureVerifierPort>,
    ) -> Result<Self, CalibrationError> {
        let obs = ContainerView::parse_unclassified(raw)?;
        let view = obs.into_inner();
        verify_calibration_view_security(&view, policy, digest_port, sig_port)?;
        Self::decode_from_view(&view, expected)
    }

    fn decode_from_view(
        view: &ContainerView<'_>,
        expected: &CalibrationFingerprint,
    ) -> Result<Self, CalibrationError> {
        let hdr = view.header();
        if hdr.profile_kind != CONTAINER_PROFILE_CACHE || hdr.domain_tag != 0 {
            return Err(CalibrationError::Malformed);
        }
        let required_flags = CONTAINER_FLAG_COMPILED_CACHE | CONTAINER_FLAG_LOCAL;
        let forbidden_flags = CONTAINER_FLAG_SNAPSHOT | CONTAINER_FLAG_PORTABLE_PACKAGE;
        if (hdr.container_flags & required_flags) != required_flags
            || (hdr.container_flags & forbidden_flags) != 0
        {
            return Err(CalibrationError::Malformed);
        }
        for idx in 0..view.section_count() {
            let (entry, _) = view.section_at(idx).ok_or(CalibrationError::Malformed)?;
            let is_known_calib = matches!(
                entry.kind,
                SECTION_CALIBRATION_META
                    | SECTION_CALIBRATION_PRIOR
                    | SECTION_CALIBRATION_ENVELOPE
                    | SECTION_CALIBRATION_REFS
                    | SECTION_CALIBRATION_STEER
                    | SECTION_CALIBRATION_SIMHASH
                    | SECTION_KIND_CONTENT_HASH
                    | SECTION_KIND_SIGNATURE
            );
            if !is_known_calib {
                return Err(CalibrationError::Malformed);
            }
        }
        if hdr.topology_crc32 != expected.crc32() {
            return Err(CalibrationError::FingerprintMismatch);
        }
        let section = |kind: u16| {
            view.find_section(kind)
                .map(|(_, payload)| payload)
                .ok_or(CalibrationError::MissingSection)
        };

        let mut meta = Reader::new(section(SECTION_CALIBRATION_META)?);
        let fingerprint = CalibrationFingerprint::read(&mut meta)?;
        if fingerprint.schema_version != CALIBRATION_SCHEMA_VERSION {
            return Err(CalibrationError::SchemaMismatch);
        }
        if fingerprint != *expected {
            return Err(CalibrationError::FingerprintMismatch);
        }
        let layer_mask = meta.u64()?;
        let simhash_seed = meta.u64()?;
        let band_mask = meta.u32()?;
        let min_bands = meta.take(1)?[0];
        let max_hamming = meta.take(1)?[0];
        if meta.u16()? != 0 {
            return Err(CalibrationError::Malformed);
        }
        let steer_max_rad = meta.f32()?;
        if !meta.finished()
            || min_bands > 4
            || max_hamming > 32
            || steer_max_rad < 0.0
            || fingerprint.activation_dim == 0
        {
            return Err(CalibrationError::Malformed);
        }
        let dim = fingerprint.activation_dim as usize;

        let mut prior = Reader::new(section(SECTION_CALIBRATION_PRIOR)?);
        let sample_count = prior.u32()? as usize;
        let basis_len = prior.u32()? as usize;
        if basis_len > 64 {
            return Err(CalibrationError::Malformed);
        }
        let mean = prior.f32_vec(dim)?;
        let mut common_basis = Vec::with_capacity(basis_len);
        for _ in 0..basis_len {
            common_basis.push(prior.f32_vec(dim)?);
        }
        if !prior.finished() {
            return Err(CalibrationError::Malformed);
        }

        let mut env = Reader::new(section(SECTION_CALIBRATION_ENVELOPE)?);
        let env_samples = env.u32()? as usize;
        let envelope = NullCalibrationEnvelope {
            sample_count: env_samples,
            ood_coh_median: env.f32()?,
            ood_coh_mad: env.f32()?,
            calibrated_min_coherence: env.f32()?,
            ood_unexp_median: env.f32()?,
            ood_unexp_mad: env.f32()?,
            calibrated_max_unexplained: env.f32()?,
            guard_margin_median: env.f32()?,
            guard_margin_mad: env.f32()?,
            calibrated_max_guard_margin: env.f32()?,
        };
        if !env.finished() {
            return Err(CalibrationError::Malformed);
        }

        let mut refs = Reader::new(section(SECTION_CALIBRATION_REFS)?);
        let n_refs = refs.u32()? as usize;
        if n_refs == 0 || n_refs > 4096 {
            return Err(CalibrationError::Malformed);
        }
        let mut neutral_refs = Vec::with_capacity(n_refs);
        for _ in 0..n_refs {
            neutral_refs.push(refs.f32_vec(dim)?);
        }
        if !refs.finished() {
            return Err(CalibrationError::Malformed);
        }

        let steer_bytes = section(SECTION_CALIBRATION_STEER)?;
        if steer_bytes.len() != MAX_LANES * VECTOR_LEN {
            return Err(CalibrationError::Malformed);
        }
        let mut lane_steering = [[0i8; VECTOR_LEN]; MAX_LANES];
        for (lane, chunk) in lane_steering
            .iter_mut()
            .zip(steer_bytes.as_chunks::<VECTOR_LEN>().0)
        {
            for (dst, &b) in lane.iter_mut().zip(chunk.iter()) {
                let v = b as i8;
                if v == i8::MIN {
                    return Err(CalibrationError::Malformed);
                }
                *dst = v;
            }
        }

        let mut sh = Reader::new(section(SECTION_CALIBRATION_SIMHASH)?);
        let sh_tag = sh.take(1)?[0];
        if sh.take(3)? != [0, 0, 0] {
            return Err(CalibrationError::Malformed);
        }
        let simhash_projection = match sh_tag {
            0 => SimHashProjection::RandomRademacher { seed: sh.u64()? },
            1 => {
                let count = sh.u32()? as usize;
                if count != dim {
                    return Err(CalibrationError::Malformed);
                }
                let raw = sh.take(count.checked_mul(4).ok_or(CalibrationError::Malformed)?)?;
                let mut packed_signs = Vec::with_capacity(count);
                for c in raw.as_chunks::<4>().0 {
                    packed_signs.push(u32::from_le_bytes(*c));
                }
                SimHashProjection::AlignedRademacher { packed_signs }
            }
            2 => {
                let count = sh.u32()? as usize;
                if count != SIMHASH_BITS {
                    return Err(CalibrationError::Malformed);
                }
                let mut axes = Vec::with_capacity(count);
                for _ in 0..count {
                    axes.push(sh.f32_vec(dim)?);
                }
                SimHashProjection::ContinuousOrthogonal { axes }
            }
            _ => return Err(CalibrationError::Malformed),
        };
        if !sh.finished() {
            return Err(CalibrationError::Malformed);
        }

        Ok(Self {
            fingerprint,
            layer_mask,
            simhash_seed,
            sig_policy: SigMatchPolicy {
                band_mask,
                min_bands,
                max_hamming,
            },
            steer_max_rad,
            base_prior: BasePriorProfile {
                sample_count,
                mean,
                common_basis,
            },
            envelope,
            neutral_refs,
            lane_steering,
            simhash_projection,
        })
    }
}
