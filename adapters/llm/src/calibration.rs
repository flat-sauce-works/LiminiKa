// name: adapters/llm/src/calibration.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Disposable compiled model calibration cache (`.lmnkc`): a pure binary codec for startup
//! calibration
//! results plus the deterministic calibrate routine that produces them.
//!
//! The codec wraps `Lv.2` [`liminika_core::container`] (64-byte aligned, CRC32-protected, custom
//! section namespace `0x0100..=0xFEFF`, flags `COMPILED_CACHE | LOCAL`). It performs **no file
//! I/O**: callers hand in and receive plain byte slices, keeping the `adapter` / `host`
//! responsibility boundary strictly orthogonal. Every decode path is fail-closed: a fingerprint
//! mismatch,
//! schema mismatch, CRC32 corruption, truncation, or any non-finite float yields an error so the
//! caller can safely fall back to a fresh calibrate.

use liminika_core::{ContainerError, CoreCryptoError, VECTOR_LEN, compute_crc32_ieee};
use liminika_kernel::MAX_LANES;
use liminika_projection::alignment::select_stages_by_alignment;
use liminika_projection::base_prior::BasePriorProfile;
use liminika_projection::geometry::cosine_similarity;
use liminika_projection::null_calibration::NullCalibrationEnvelope;
use liminika_projection::procrustes::quantize_phase_deltas_q7;
use liminika_projection::simhash::{
    DEFAULT_SIMHASH_SEED, SigMatchPolicy, SimHashMode, SimHashProjection,
    build_orthogonal_simhash_axes, pack_axes_to_rademacher_signs,
};

pub use crate::calibration_io::CalibrationIntegrityPolicy;
use crate::calibration_io::Reader;
use crate::kernel_adapter::LANE_MEMORY_STEER;
use crate::math::{RopeGeometry, compute_procrustes_phase_deltas_rad};
use crate::pooling::{NullProbeSample, classify_script_group, fit_null_envelope_from_probes};

/// Calibration schema version (`1`: `tokenizer_hash`, `0x0300..=0x0305` band, zero-pad and
/// semantic validation, and `CONTAINER_PROFILE_CACHE`).
pub const CALIBRATION_SCHEMA_VERSION: u32 = 1;

const CACHE_FP_DOMAIN: &[u8] = b"LMNK-V1-CACHE-FP\0";

/// `.lmnkc` section `0x0300`: fingerprint, layer mask, signature policy, steering scale.
pub const SECTION_CALIBRATION_META: u16 = 0x0300;
/// `.lmnkc` section `0x0301`: [`BasePriorProfile`] mean and common-mode basis.
pub const SECTION_CALIBRATION_PRIOR: u16 = 0x0301;
/// `.lmnkc` section `0x0302`: [`NullCalibrationEnvelope`] statistics.
pub const SECTION_CALIBRATION_ENVELOPE: u16 = 0x0302;
/// `.lmnkc` section `0x0303`: residualized neutral reference vectors.
pub const SECTION_CALIBRATION_REFS: u16 = 0x0303;
/// `.lmnkc` section `0x0304`: per-lane signed Q0.7 steering vectors.
pub const SECTION_CALIBRATION_STEER: u16 = 0x0304;
/// `.lmnkc` section `0x0305`: calibrated SimHash hyperplane projection (random, aligned, or continuous).
pub const SECTION_CALIBRATION_SIMHASH: u16 = 0x0305;

/// FNV-1a 64-bit offset basis.
pub const FNV1A64_OFFSET: u64 = 0xCBF2_9CE4_8422_2325;
const FNV1A64_PRIME: u64 = 0x0000_0100_0000_01B3;

/// Folds `bytes` into a running FNV-1a 64-bit hash (deterministic, dependency-free).
#[must_use]
pub fn fnv1a64_update(mut hash: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(FNV1A64_PRIME);
    }
    hash
}

/// Hashes an ordered probe text set (length-prefixed so concatenation is unambiguous).
#[must_use]
pub fn hash_probe_set(texts: &[&str]) -> u64 {
    let mut h = FNV1A64_OFFSET;
    for t in texts {
        h = fnv1a64_update(h, &(t.len() as u64).to_le_bytes());
        h = fnv1a64_update(h, t.as_bytes());
    }
    h
}

/// Identity of the model, tokenizer, and calibration inputs a calibration was derived from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CalibrationFingerprint {
    /// Caller-computed hash of the model file identity (length plus header and tensor-table bytes).
    pub model_hash: u64,
    /// Caller-computed 32-byte tokenizer identity digest (e.g., BLAKE3 of tokenizer asset bytes).
    pub tokenizer_hash: [u8; 32],
    /// Hash of the ordered neutral probe set ([`hash_probe_set`]).
    pub probe_set_hash: u64,
    /// Flattened pooled activation dimension (`num_q_heads * rotary_dim`).
    pub activation_dim: u32,
    /// Transformer layer count.
    pub num_layers: u16,
    /// Query head count.
    pub num_q_heads: u16,
    /// Rotary dimension per head.
    pub rotary_dim: u16,
    /// Calibration schema version ([`CALIBRATION_SCHEMA_VERSION`]).
    pub schema_version: u32,
}

impl CalibrationFingerprint {
    /// Builds the expected fingerprint for `geom`, a model hash, a 32-byte tokenizer hash, and a
    /// probe set.
    #[must_use]
    pub fn new(
        model_hash: u64,
        tokenizer_hash: [u8; 32],
        probe_texts: &[&str],
        geom: RopeGeometry,
    ) -> Self {
        Self {
            model_hash,
            tokenizer_hash,
            probe_set_hash: hash_probe_set(probe_texts),
            activation_dim: geom.q_rot_len() as u32,
            num_layers: geom.num_layers as u16,
            num_q_heads: geom.num_q_heads as u16,
            rotary_dim: geom.rotary_dim as u16,
            schema_version: CALIBRATION_SCHEMA_VERSION,
        }
    }

    pub(crate) fn write(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.model_hash.to_le_bytes());
        out.extend_from_slice(&self.tokenizer_hash);
        out.extend_from_slice(&self.probe_set_hash.to_le_bytes());
        out.extend_from_slice(&self.activation_dim.to_le_bytes());
        out.extend_from_slice(&self.num_layers.to_le_bytes());
        out.extend_from_slice(&self.num_q_heads.to_le_bytes());
        out.extend_from_slice(&self.rotary_dim.to_le_bytes());
        out.extend_from_slice(&[0u8; 2]);
        out.extend_from_slice(&self.schema_version.to_le_bytes());
    }

    pub(crate) fn read(r: &mut Reader<'_>) -> Result<Self, CalibrationError> {
        let model_hash = r.u64()?;
        let mut tokenizer_hash = [0u8; 32];
        tokenizer_hash.copy_from_slice(r.take(32)?);
        let probe_set_hash = r.u64()?;
        let activation_dim = r.u32()?;
        let num_layers = r.u16()?;
        let num_q_heads = r.u16()?;
        let rotary_dim = r.u16()?;
        if r.u16()? != 0 {
            return Err(CalibrationError::Malformed);
        }
        let schema_version = r.u32()?;
        Ok(Self {
            model_hash,
            tokenizer_hash,
            probe_set_hash,
            activation_dim,
            num_layers,
            num_q_heads,
            rotary_dim,
            schema_version,
        })
    }

    /// Returns the domain-separated CRC32 (`LMNK-V1-CACHE-FP\0`) of the canonical fingerprint
    /// bytes (stored in the `.lmnkc` container header `topology_crc32`).
    #[must_use]
    pub fn crc32(&self) -> u32 {
        let mut buf = Vec::with_capacity(CACHE_FP_DOMAIN.len() + 64);
        buf.extend_from_slice(CACHE_FP_DOMAIN);
        self.write(&mut buf);
        compute_crc32_ieee(&buf)
    }
}

/// Fail-closed calibration codec errors (callers should fall back to a fresh calibrate).
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CalibrationError {
    /// `Lv.2` container framing, version, namespace, or CRC32 fault.
    Container(ContainerError),
    /// Fingerprint differs from the expected model, probe set, or geometry.
    FingerprintMismatch,
    /// Calibration schema version differs from [`CALIBRATION_SCHEMA_VERSION`].
    SchemaMismatch,
    /// A required section is missing.
    MissingSection,
    /// A payload is truncated, mis-sized, or internally inconsistent.
    Malformed,
    /// A float payload contains `NaN` or infinity.
    NonFinite,
    /// Container carries `0xFF01`/`0xFF02` security sections but was passed to CRC-only `decode`
    /// instead of `decode_verified`.
    IntegrityVerificationRequired,
    /// Embedded `0xFF01` digest disagreed with the recomputed canonical `LMNK-V1-HASH` digest.
    ContentHashMismatch,
    /// Embedded `0xFF02` signature failed strict cryptographic verification.
    SignatureVerificationFailed,
    /// Embedded `0xFF02` signature appeared without a paired `0xFF01` content hash.
    SignatureWithoutContentHash,
    /// Container did not satisfy the caller's [`CalibrationIntegrityPolicy`].
    PolicyRequirementUnmet,
    /// Security frame carried a structurally sound unknown PQ or fork-band scheme
    /// (`Lacuna::Exterior`).
    UnsupportedCryptoScheme(u8),
    /// Caller supplied an invalid or weak verifying public key.
    InvalidKey,
}

impl From<ContainerError> for CalibrationError {
    fn from(e: ContainerError) -> Self {
        Self::Container(e)
    }
}

impl From<CoreCryptoError> for CalibrationError {
    fn from(e: CoreCryptoError) -> Self {
        match e {
            CoreCryptoError::InvalidKey => Self::InvalidKey,
            CoreCryptoError::SignatureVerificationFailed => Self::SignatureVerificationFailed,
            CoreCryptoError::Container(ce) => Self::Container(ce),
            _ => Self::Malformed,
        }
    }
}

impl std::fmt::Display for CalibrationError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Container(e) => write!(f, "container framing/CRC32 error: {e:?}"),
            Self::FingerprintMismatch => write!(f, "calibration fingerprint mismatch"),
            Self::SchemaMismatch => write!(f, "calibration schema version mismatch"),
            Self::MissingSection => write!(f, "missing required calibration section"),
            Self::Malformed => write!(f, "malformed calibration payload"),
            Self::NonFinite => write!(f, "non-finite float in calibration payload"),
            Self::IntegrityVerificationRequired => f.write_str(
                "calibration container carries security sections and requires decode_verified",
            ),
            Self::ContentHashMismatch => f.write_str("calibration content hash mismatch"),
            Self::SignatureVerificationFailed => {
                f.write_str("calibration signature verification failed")
            }
            Self::SignatureWithoutContentHash => {
                f.write_str("calibration signature present without paired content hash")
            }
            Self::PolicyRequirementUnmet => {
                f.write_str("calibration integrity policy requirement unmet")
            }
            Self::UnsupportedCryptoScheme(s) => {
                write!(f, "unsupported calibration cryptographic scheme {s}")
            }
            Self::InvalidKey => f.write_str("invalid or weak calibration verifying key"),
        }
    }
}

impl std::error::Error for CalibrationError {}

/// Complete startup calibration result (the disposable `.lmnkc` calibration cache of one model).
#[derive(Debug, Clone, PartialEq)]
pub struct CalibrationProfile {
    /// Identity of the model and calibration inputs.
    pub fingerprint: CalibrationFingerprint,
    /// CKA-selected steering and probe layer bitmask.
    pub layer_mask: u64,
    /// Deterministic SimHash seed.
    pub simhash_seed: u64,
    /// Candidate signature policy layered over the `Lv.0` 32-bit `locality_sig`.
    pub sig_policy: SigMatchPolicy,
    /// Maximum steering phase in radians used to quantize and apply lane vectors.
    pub steer_max_rad: f32,
    /// Neutral activation mean and common-mode basis.
    pub base_prior: BasePriorProfile,
    /// Out-of-sample null calibration envelope.
    pub envelope: NullCalibrationEnvelope,
    /// Residualized neutral reference vectors (for neutral coherence and guard margins).
    pub neutral_refs: Vec<Vec<f32>>,
    /// Per-lane signed Q0.7 steering vectors.
    pub lane_steering: [[i8; VECTOR_LEN]; MAX_LANES],
    /// Calibrated SimHash projection table (random `+-1`, aligned `+-1`, or continuous `f32`).
    pub simhash_projection: SimHashProjection,
}

impl CalibrationProfile {
    /// Estimates the heap + struct CPU RAM bytes occupied by this immutable model artifact
    /// (`BasePriorProfile`, `neutral_refs`, and `SimHashProjection`).
    #[must_use]
    pub fn estimated_ram_bytes(&self) -> usize {
        let prior_bytes = self.base_prior.mean.len() * core::mem::size_of::<f32>()
            + self
                .base_prior
                .common_basis
                .iter()
                .map(|b| b.len() * core::mem::size_of::<f32>())
                .sum::<usize>();
        let refs_bytes: usize = self
            .neutral_refs
            .iter()
            .map(|r| r.len() * core::mem::size_of::<f32>())
            .sum();
        let simhash_bytes = match &self.simhash_projection {
            SimHashProjection::RandomRademacher { .. } => core::mem::size_of::<u64>(),
            SimHashProjection::AlignedRademacher { packed_signs } => {
                packed_signs.len() * core::mem::size_of::<u32>()
            }
            SimHashProjection::ContinuousOrthogonal { axes } => axes
                .iter()
                .map(|a| a.len() * core::mem::size_of::<f32>())
                .sum(),
        };
        core::mem::size_of::<Self>() + prior_bytes + refs_bytes + simhash_bytes
    }
}

/// Tunables for [`calibrate_from_probes`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CalibrationConfig {
    /// Number of CKA-selected layers.
    pub cka_target_layers: usize,
    /// Common-mode basis rank of the [`BasePriorProfile`].
    pub prior_rank: usize,
    /// Maximum steering phase in radians.
    pub steer_max_rad: f32,
    /// Candidate signature policy stored in the artifact.
    pub sig_policy: SigMatchPolicy,
    /// Hyperplane projection mode stored in `SECTION_CALIBRATION_SIMHASH`.
    pub simhash_mode: SimHashMode,
}

impl Default for CalibrationConfig {
    fn default() -> Self {
        Self {
            cka_target_layers: 4,
            prior_rank: 8,
            steer_max_rad: 0.12,
            sig_policy: SigMatchPolicy::HAMMING_32,
            simhash_mode: SimHashMode::AlignedRademacher,
        }
    }
}

fn pool_layers(per_layer: &[Vec<Vec<f32>>], mask: u64, probe_idx: usize, dim: usize) -> Vec<f32> {
    let mut acc = vec![0.0_f64; dim];
    let mut count = 0usize;
    for (l, probes) in per_layer.iter().enumerate().take(64) {
        if ((mask >> l) & 1) == 0 {
            continue;
        }
        if let Some(v) = probes.get(probe_idx)
            && v.len() == dim
        {
            for (a, &x) in acc.iter_mut().zip(v.iter()) {
                *a += f64::from(x);
            }
            count += 1;
        }
    }
    if count == 0 {
        return vec![0.0; dim];
    }
    let inv = 1.0 / (count as f64);
    acc.into_iter().map(|s| (s * inv) as f32).collect()
}

/// Deterministically calibrates a [`CalibrationProfile`] from per-layer pooled neutral probe activations
/// (`per_layer_probes[layer][probe]`): CKA layer selection, 2-fold cross-fitted null calibration,
/// anisotropy prior, residualized neutral references, and a Procrustes steering basis.
///
/// Returns `None` fail-closed when the probe set is too small or degenerate.
#[must_use]
pub fn calibrate_from_probes(
    per_layer_probes: &[Vec<Vec<f32>>],
    probe_texts: &[&str],
    fingerprint: CalibrationFingerprint,
    geom: RopeGeometry,
    cfg: CalibrationConfig,
) -> Option<CalibrationProfile> {
    calibrate_from_probes_with_layer_mask(
        per_layer_probes,
        probe_texts,
        fingerprint,
        geom,
        cfg,
        None,
    )
}

/// Same as [`calibrate_from_probes`] but lets the caller supply an externally chosen steering layer
/// bitmask (`Some(mask)`) instead of the self-selected CKA layers. All scalar calibration
/// (null envelope, anisotropy prior, neutral references, Procrustes basis) is still fitted on the
/// activations of the *mask's own layers*, never copied from another model.
///
/// Returns `None` fail-closed when `layer_mask` is zero or selects no layer present in
/// `per_layer_probes`, in addition to the [`calibrate_from_probes`] failure conditions.
#[must_use]
pub fn calibrate_from_probes_with_layer_mask(
    per_layer_probes: &[Vec<Vec<f32>>],
    probe_texts: &[&str],
    fingerprint: CalibrationFingerprint,
    geom: RopeGeometry,
    cfg: CalibrationConfig,
    layer_mask_override: Option<u64>,
) -> Option<CalibrationProfile> {
    let n = probe_texts.len();
    let dim = geom.q_rot_len();
    if n < 8 || dim == 0 || fingerprint.activation_dim as usize != dim {
        return None;
    }

    let layer_mask = match layer_mask_override {
        Some(mask) => {
            let populated = per_layer_probes
                .iter()
                .enumerate()
                .take(64)
                .filter(|(l, probes)| ((mask >> l) & 1) != 0 && !probes.is_empty())
                .count();
            if populated == 0 {
                return None;
            }
            mask
        }
        None => select_stages_by_alignment(per_layer_probes, cfg.cka_target_layers).stage_mask,
    };
    let pooled: Vec<Vec<f32>> = (0..n)
        .map(|i| pool_layers(per_layer_probes, layer_mask, i, dim))
        .collect();

    // Non-leaking 2-fold cross-fitted OOD null calibration.
    let (mut fold_a, mut fold_b) = (Vec::new(), Vec::new());
    for (i, v) in pooled.iter().enumerate() {
        if i.is_multiple_of(2) {
            fold_a.push(v.clone());
        } else {
            fold_b.push(v.clone());
        }
    }
    let prior_a = BasePriorProfile::fit(&fold_a, cfg.prior_rank);
    let prior_b = BasePriorProfile::fit(&fold_b, cfg.prior_rank);
    let res_a: Vec<Vec<f32>> = fold_a.iter().map(|v| prior_a.residualize(v).0).collect();
    let res_b: Vec<Vec<f32>> = fold_b.iter().map(|v| prior_b.residualize(v).0).collect();

    let mut samples = Vec::with_capacity(n);
    for (i, (text, vec)) in probe_texts.iter().zip(pooled.iter()).enumerate() {
        let (other_prior, other_refs) = if i.is_multiple_of(2) {
            (&prior_b, &res_b)
        } else {
            (&prior_a, &res_a)
        };
        let (res, rho) = other_prior.residualize(vec);
        let max_coh = other_refs
            .iter()
            .map(|r| cosine_similarity(&res, r))
            .fold(0.0_f32, f32::max);
        samples.push(NullProbeSample {
            script: classify_script_group(text),
            coherence: max_coh,
            unexplained_ratio: rho,
            guard_margin: -max_coh,
        });
    }
    let envelope = fit_null_envelope_from_probes(&samples)?;
    let base_prior = BasePriorProfile::fit(&pooled, cfg.prior_rank);
    if base_prior.sample_count == 0 {
        return None;
    }
    let neutral_refs: Vec<Vec<f32>> = pooled.iter().map(|v| base_prior.residualize(v).0).collect();

    let deltas = compute_procrustes_phase_deltas_rad(geom, &pooled[0], &pooled[n / 2]);
    let mut lane_steering = [[0i8; VECTOR_LEN]; MAX_LANES];
    lane_steering[LANE_MEMORY_STEER] = quantize_phase_deltas_q7(&deltas, cfg.steer_max_rad);

    let simhash_projection = match cfg.simhash_mode {
        SimHashMode::RandomRademacher => SimHashProjection::RandomRademacher {
            seed: DEFAULT_SIMHASH_SEED,
        },
        SimHashMode::AlignedRademacher => {
            if let Some(axes) =
                build_orthogonal_simhash_axes(&neutral_refs, dim, DEFAULT_SIMHASH_SEED)
                && let Some(packed_signs) = pack_axes_to_rademacher_signs(&axes, dim)
            {
                SimHashProjection::AlignedRademacher { packed_signs }
            } else {
                SimHashProjection::RandomRademacher {
                    seed: DEFAULT_SIMHASH_SEED,
                }
            }
        }
        SimHashMode::ContinuousOrthogonal => {
            if let Some(axes) =
                build_orthogonal_simhash_axes(&neutral_refs, dim, DEFAULT_SIMHASH_SEED)
            {
                SimHashProjection::ContinuousOrthogonal { axes }
            } else {
                SimHashProjection::RandomRademacher {
                    seed: DEFAULT_SIMHASH_SEED,
                }
            }
        }
    };

    Some(CalibrationProfile {
        fingerprint,
        layer_mask,
        simhash_seed: DEFAULT_SIMHASH_SEED,
        sig_policy: cfg.sig_policy,
        steer_max_rad: cfg.steer_max_rad,
        base_prior,
        envelope,
        neutral_refs,
        lane_steering,
        simhash_projection,
    })
}

#[cfg(test)]
mod tests {
    use liminika_core::{
        CONTAINER_DOMAIN_TAG_CORE, CONTAINER_FLAG_COMPILED_CACHE, CONTAINER_FLAG_LOCAL,
        CONTAINER_FLAG_PORTABLE_PACKAGE, CONTAINER_FLAG_SNAPSHOT, CONTAINER_PROFILE_CACHE,
        ContainerView, DigestPort, HashScheme, SECTION_KIND_CONTENT_HASH, SECTION_KIND_SIGNATURE,
        SectionInput, SigScheme, SignatureVerifierPort, encode_container, required_container_len,
    };
    use liminika_liminal::Unclassified;

    use super::*;
    use crate::calibration_io::encode_v1_crypto_frame;
    use crate::math::RopeLayout;

    fn geom() -> RopeGeometry {
        RopeGeometry {
            layout: RopeLayout::HalfSplit,
            head_dim: 16,
            rotary_dim: 16,
            num_q_heads: 4,
            num_kv_heads: 2,
            num_layers: 4,
        }
    }

    fn synth(dim: usize, seed: u64) -> Vec<f32> {
        let mut s = seed;
        (0..dim)
            .map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (((s >> 33) as f32) / ((1u64 << 31) as f32)) * 2.0 - 1.0
            })
            .collect()
    }

    fn sample_artifact_with_mode(
        mode: SimHashMode,
    ) -> (CalibrationProfile, CalibrationFingerprint) {
        let texts: Vec<String> = (0..12).map(|i| format!("neutral probe {i}")).collect();
        let refs: Vec<&str> = texts.iter().map(String::as_str).collect();
        let dim = geom().q_rot_len();
        let per_layer: Vec<Vec<Vec<f32>>> = (0..4)
            .map(|l| {
                (0..12)
                    .map(|i| synth(dim, 10 * l as u64 + i as u64 + 1))
                    .collect()
            })
            .collect();
        let fp = CalibrationFingerprint::new(0xABCD, [0x11u8; 32], &refs, geom());
        let cfg = CalibrationConfig {
            cka_target_layers: 2,
            prior_rank: 2,
            steer_max_rad: 0.12,
            sig_policy: SigMatchPolicy::HAMMING_32,
            simhash_mode: mode,
        };
        let art = calibrate_from_probes(&per_layer, &refs, fp, geom(), cfg).expect("calibrate");
        (art, fp)
    }

    fn sample_artifact() -> (CalibrationProfile, CalibrationFingerprint) {
        sample_artifact_with_mode(SimHashMode::AlignedRademacher)
    }

    #[test]
    fn layer_mask_override_is_honored_deterministic_and_fail_closed_when_empty() {
        let texts: Vec<String> = (0..12).map(|i| format!("neutral probe {i}")).collect();
        let refs: Vec<&str> = texts.iter().map(String::as_str).collect();
        let dim = geom().q_rot_len();
        let per_layer: Vec<Vec<Vec<f32>>> = (0..4)
            .map(|l| {
                (0..12)
                    .map(|i| synth(dim, 10 * l as u64 + i as u64 + 1))
                    .collect()
            })
            .collect();
        let fp = CalibrationFingerprint::new(0xABCD, [0x11u8; 32], &refs, geom());
        let cfg = CalibrationConfig {
            cka_target_layers: 2,
            prior_rank: 2,
            ..CalibrationConfig::default()
        };
        let forced =
            calibrate_from_probes_with_layer_mask(&per_layer, &refs, fp, geom(), cfg, Some(0b0110))
                .expect("forced calibrate");
        assert_eq!(forced.layer_mask, 0b0110);
        let again =
            calibrate_from_probes_with_layer_mask(&per_layer, &refs, fp, geom(), cfg, Some(0b0110))
                .expect("forced calibrate again");
        assert_eq!(forced, again);
        let other =
            calibrate_from_probes_with_layer_mask(&per_layer, &refs, fp, geom(), cfg, Some(0b1001))
                .expect("other mask");
        assert_ne!(forced.base_prior, other.base_prior);
        assert!(
            calibrate_from_probes_with_layer_mask(&per_layer, &refs, fp, geom(), cfg, Some(0))
                .is_none()
        );
        assert!(
            calibrate_from_probes_with_layer_mask(
                &per_layer,
                &refs,
                fp,
                geom(),
                cfg,
                Some(1 << 40)
            )
            .is_none()
        );
        let selected =
            calibrate_from_probes(&per_layer, &refs, fp, geom(), cfg).expect("auto calibrate");
        let via_none =
            calibrate_from_probes_with_layer_mask(&per_layer, &refs, fp, geom(), cfg, None)
                .expect("none");
        assert_eq!(selected, via_none);
    }

    #[test]
    fn calibration_roundtrip_is_bit_exact_for_all_three_simhash_modes() {
        for mode in [
            SimHashMode::RandomRademacher,
            SimHashMode::AlignedRademacher,
            SimHashMode::ContinuousOrthogonal,
        ] {
            let (art, fp) = sample_artifact_with_mode(mode);
            let (again, _) = sample_artifact_with_mode(mode);
            assert_eq!(art, again);
            assert_eq!(art.simhash_projection.mode(), mode);
            let bytes = art.encode().unwrap();
            assert_eq!(bytes.len() % 64, 0);
            let back = CalibrationProfile::decode(&bytes, &fp).unwrap();
            assert_eq!(back, art);
        }
    }

    #[test]
    fn calibration_v1_rejects_unsupported_schema_version_fail_closed() {
        let (art, fp_v1) = sample_artifact();
        let bytes_v1 = art.encode().unwrap();
        let view = ContainerView::parse(&bytes_v1).unwrap();

        // Build a container carrying an unsupported schema_version (2 != 1).
        let mut fp_bad = fp_v1;
        fp_bad.schema_version = 2;
        let mut meta_bad = view
            .find_section(SECTION_CALIBRATION_META)
            .unwrap()
            .1
            .to_vec();
        // Patch schema_version (bytes 60..64 of meta section) to 2.
        meta_bad[60..64].copy_from_slice(&2u32.to_le_bytes());

        let payloads: Vec<(u16, Vec<u8>)> = [
            SECTION_CALIBRATION_META,
            SECTION_CALIBRATION_PRIOR,
            SECTION_CALIBRATION_ENVELOPE,
            SECTION_CALIBRATION_REFS,
            SECTION_CALIBRATION_STEER,
            SECTION_CALIBRATION_SIMHASH,
        ]
        .iter()
        .map(|&k| {
            let p = if k == SECTION_CALIBRATION_META {
                meta_bad.clone()
            } else {
                view.find_section(k).unwrap().1.to_vec()
            };
            (k, p)
        })
        .collect();
        let inputs: Vec<SectionInput<'_>> = payloads
            .iter()
            .map(|(k, p)| SectionInput {
                kind: *k,
                flags: 0,
                payload: p,
            })
            .collect();
        let mut out_bad = vec![0u8; required_container_len(&inputs).unwrap()];
        let n = encode_container(
            CONTAINER_PROFILE_CACHE,
            CONTAINER_FLAG_COMPILED_CACHE | CONTAINER_FLAG_LOCAL,
            fp_bad.crc32(),
            0,
            &inputs,
            &mut out_bad,
        )
        .unwrap();

        // Reject under v1 expected fingerprint (FingerprintMismatch on header CRC32).
        assert_eq!(
            CalibrationProfile::decode(&out_bad[..n], &fp_v1),
            Err(CalibrationError::FingerprintMismatch)
        );
        // Even if caller passes a forged schema_version=2 fingerprint, schema_version != 1 fails closed.
        assert_eq!(
            CalibrationProfile::decode(&out_bad[..n], &fp_bad),
            Err(CalibrationError::SchemaMismatch)
        );
    }

    #[test]
    fn calibration_decode_fails_closed_on_every_fault_class() {
        let (art, fp) = sample_artifact();
        let bytes = art.encode().unwrap();

        // Fingerprint mismatch (different model hash, probe set, or geometry).
        let mut other = fp;
        other.model_hash ^= 1;
        assert_eq!(
            CalibrationProfile::decode(&bytes, &other),
            Err(CalibrationError::FingerprintMismatch)
        );
        let mut other = fp;
        other.probe_set_hash ^= 1;
        assert_eq!(
            CalibrationProfile::decode(&bytes, &other),
            Err(CalibrationError::FingerprintMismatch)
        );

        // Schema mismatch is rejected even when the header CRC matches the expectation.
        let mut other = fp;
        other.schema_version += 1;
        assert_eq!(
            CalibrationProfile::decode(&bytes, &other),
            Err(CalibrationError::FingerprintMismatch)
        );

        // Truncation at every coarse length is rejected.
        for cut in [
            0,
            10,
            63,
            64,
            bytes.len() / 2,
            bytes.len() - 64,
            bytes.len() - 1,
        ] {
            assert!(
                CalibrationProfile::decode(&bytes[..cut], &fp).is_err(),
                "cut {cut}"
            );
        }

        // Single-byte corruption is either rejected by CRC32 or lands in inert alignment padding,
        // in which case the decoded artifact is still bit-identical to the original.
        let mut rejected = 0usize;
        for pos in 0..bytes.len() {
            let mut bad = bytes.clone();
            bad[pos] ^= 0x5A;
            match CalibrationProfile::decode(&bad, &fp) {
                Err(_) => rejected += 1,
                Ok(decoded) => assert_eq!(decoded, art, "silent corruption at {pos}"),
            }
        }
        assert!(rejected >= 64, "too few rejections: {rejected}");
        for pos in 0..64 {
            let mut bad = bytes.clone();
            bad[pos] ^= 0x01;
            assert!(
                CalibrationProfile::decode(&bad, &fp).is_err(),
                "header byte {pos}"
            );
        }
        // Version mismatch (container version word at offset 4).
        let mut bad = bytes.clone();
        bad[4] ^= 1;
        assert_eq!(
            CalibrationProfile::decode(&bad, &fp),
            Err(CalibrationError::Container(ContainerError::VersionMismatch))
        );
    }

    #[test]
    fn calibration_rejects_non_finite_floats_on_encode_and_decode() {
        let (mut art, fp) = sample_artifact();
        art.base_prior.mean[0] = f32::NAN;
        assert_eq!(art.encode(), Err(CalibrationError::NonFinite));

        // Forge a container whose payload CRC is valid but carries an infinity.
        let (good, _) = sample_artifact();
        let mut env = Vec::new();
        env.extend_from_slice(&12u32.to_le_bytes());
        for i in 0..9 {
            let v = if i == 3 { f32::INFINITY } else { 0.5 };
            env.extend_from_slice(&v.to_le_bytes());
        }
        let bytes = good.encode().unwrap();
        let view = ContainerView::parse(&bytes).unwrap();
        let payloads: Vec<(u16, Vec<u8>)> = [
            SECTION_CALIBRATION_META,
            SECTION_CALIBRATION_PRIOR,
            SECTION_CALIBRATION_ENVELOPE,
            SECTION_CALIBRATION_REFS,
            SECTION_CALIBRATION_STEER,
            SECTION_CALIBRATION_SIMHASH,
        ]
        .iter()
        .map(|&k| {
            let p = if k == SECTION_CALIBRATION_ENVELOPE {
                env.clone()
            } else {
                view.find_section(k).unwrap().1.to_vec()
            };
            (k, p)
        })
        .collect();
        let inputs: Vec<SectionInput<'_>> = payloads
            .iter()
            .map(|(k, p)| SectionInput {
                kind: *k,
                flags: 0,
                payload: p,
            })
            .collect();
        let mut out = vec![0u8; required_container_len(&inputs).unwrap()];
        let n = encode_container(
            CONTAINER_PROFILE_CACHE,
            CONTAINER_FLAG_COMPILED_CACHE | CONTAINER_FLAG_LOCAL,
            fp.crc32(),
            0,
            &inputs,
            &mut out,
        )
        .unwrap();
        assert_eq!(
            CalibrationProfile::decode(&out[..n], &fp),
            Err(CalibrationError::NonFinite)
        );
    }

    #[test]
    fn calibration_decode_rejects_missing_required_or_incompatible_container_flags() {
        let (good, fp) = sample_artifact();
        let bytes = good.encode().unwrap();
        let view = ContainerView::parse(&bytes).unwrap();
        let payloads: Vec<(u16, Vec<u8>)> = [
            SECTION_CALIBRATION_META,
            SECTION_CALIBRATION_PRIOR,
            SECTION_CALIBRATION_ENVELOPE,
            SECTION_CALIBRATION_REFS,
            SECTION_CALIBRATION_STEER,
            SECTION_CALIBRATION_SIMHASH,
        ]
        .iter()
        .map(|&k| (k, view.find_section(k).unwrap().1.to_vec()))
        .collect();
        let inputs: Vec<SectionInput<'_>> = payloads
            .iter()
            .map(|(k, p)| SectionInput {
                kind: *k,
                flags: 0,
                payload: p,
            })
            .collect();

        for bad_flags in [
            0u32,
            CONTAINER_FLAG_COMPILED_CACHE,
            CONTAINER_FLAG_LOCAL,
            CONTAINER_FLAG_SNAPSHOT | CONTAINER_FLAG_LOCAL,
            CONTAINER_FLAG_PORTABLE_PACKAGE,
            CONTAINER_FLAG_COMPILED_CACHE | CONTAINER_FLAG_PORTABLE_PACKAGE,
            CONTAINER_FLAG_COMPILED_CACHE | CONTAINER_FLAG_LOCAL | CONTAINER_FLAG_SNAPSHOT,
        ] {
            let mut out = vec![0u8; required_container_len(&inputs).unwrap()];
            let n = encode_container(
                CONTAINER_PROFILE_CACHE,
                bad_flags,
                fp.crc32(),
                0,
                &inputs,
                &mut out,
            )
            .unwrap();
            assert_eq!(
                CalibrationProfile::decode(&out[..n], &fp),
                Err(CalibrationError::Malformed),
                "expected container flags 0x{bad_flags:x} to be rejected"
            );
        }

        // Cover CalibrationError::Container (truncated/malformed wire container) and
        // CalibrationError::MissingSection (missing SECTION_CALIBRATION_SIMHASH).
        assert!(matches!(
            CalibrationProfile::decode(&[0u8; 8], &fp),
            Err(CalibrationError::Container(_))
        ));
        let partial_inputs = &inputs[..5];
        let mut partial_out = vec![0u8; required_container_len(partial_inputs).unwrap()];
        let pn = encode_container(
            CONTAINER_PROFILE_CACHE,
            CONTAINER_FLAG_COMPILED_CACHE | CONTAINER_FLAG_LOCAL,
            fp.crc32(),
            0,
            partial_inputs,
            &mut partial_out,
        )
        .unwrap();
        assert_eq!(
            CalibrationProfile::decode(&partial_out[..pn], &fp),
            Err(CalibrationError::MissingSection)
        );

        // Non-zero domain_tag and wrong profile_kind rejected fail-closed.
        let mut ts_out = vec![0u8; required_container_len(&inputs).unwrap()];
        let tsn = encode_container(
            CONTAINER_PROFILE_CACHE,
            CONTAINER_FLAG_COMPILED_CACHE | CONTAINER_FLAG_LOCAL,
            fp.crc32(),
            1_700_000_000,
            &inputs,
            &mut ts_out,
        )
        .unwrap();
        assert_eq!(
            CalibrationProfile::decode(&ts_out[..tsn], &fp),
            Err(CalibrationError::Malformed)
        );
        let mut pk_out = vec![0u8; required_container_len(&inputs).unwrap()];
        let pkn = encode_container(
            liminika_core::CONTAINER_PROFILE_STATE,
            CONTAINER_FLAG_COMPILED_CACHE | CONTAINER_FLAG_LOCAL,
            fp.crc32(),
            0,
            &inputs,
            &mut pk_out,
        )
        .unwrap();
        assert_eq!(
            CalibrationProfile::decode(&pk_out[..pkn], &fp),
            Err(CalibrationError::Malformed)
        );

        // Tokenizer hash mismatch rejected fail-closed.
        let mut other_tok = fp;
        other_tok.tokenizer_hash[0] ^= 0xFF;
        assert_eq!(
            CalibrationProfile::decode(&bytes, &other_tok),
            Err(CalibrationError::FingerprintMismatch)
        );

        // Unknown non-security section rejected fail-closed.
        let mut extra_inputs = inputs.clone();
        extra_inputs.push(SectionInput {
            kind: 0x0399,
            flags: 0,
            payload: b"rogue",
        });
        let mut extra_out = vec![0u8; required_container_len(&extra_inputs).unwrap()];
        let en = encode_container(
            CONTAINER_PROFILE_CACHE,
            CONTAINER_FLAG_COMPILED_CACHE | CONTAINER_FLAG_LOCAL,
            fp.crc32(),
            0,
            &extra_inputs,
            &mut extra_out,
        )
        .unwrap();
        assert_eq!(
            CalibrationProfile::decode(&extra_out[..en], &fp),
            Err(CalibrationError::Malformed)
        );

        // All 3 padding locations (fingerprint@58..60, meta@86..88, simhash@1..4) rejected fail-closed.
        for (sec_idx, byte_off) in [(0usize, 58usize), (0usize, 86usize), (5usize, 1usize)] {
            let mut mutated = payloads.clone();
            mutated[sec_idx].1[byte_off] = 0x01;
            let m_in: Vec<SectionInput<'_>> = mutated
                .iter()
                .map(|(k, p)| SectionInput {
                    kind: *k,
                    flags: 0,
                    payload: p,
                })
                .collect();
            let mut m_out = vec![0u8; required_container_len(&m_in).unwrap()];
            let mn = encode_container(
                CONTAINER_PROFILE_CACHE,
                CONTAINER_FLAG_COMPILED_CACHE | CONTAINER_FLAG_LOCAL,
                fp.crc32(),
                0,
                &m_in,
                &mut m_out,
            )
            .unwrap();
            assert_eq!(
                CalibrationProfile::decode(&m_out[..mn], &fp),
                Err(CalibrationError::Malformed),
                "non-zero pad at section {sec_idx} offset {byte_off} must fail closed"
            );
        }

        // Semantic checks: i8::MIN in STEER, min_bands > 4, max_hamming > 32, steer_max_rad < 0, dim == 0.
        let mut bad_steer = payloads.clone();
        bad_steer[4].1[0] = i8::MIN as u8;
        let bs_in: Vec<SectionInput<'_>> = bad_steer
            .iter()
            .map(|(k, p)| SectionInput {
                kind: *k,
                flags: 0,
                payload: p,
            })
            .collect();
        let mut bs_out = vec![0u8; required_container_len(&bs_in).unwrap()];
        let bsn = encode_container(
            CONTAINER_PROFILE_CACHE,
            CONTAINER_FLAG_COMPILED_CACHE | CONTAINER_FLAG_LOCAL,
            fp.crc32(),
            0,
            &bs_in,
            &mut bs_out,
        )
        .unwrap();
        assert_eq!(
            CalibrationProfile::decode(&bs_out[..bsn], &fp),
            Err(CalibrationError::Malformed)
        );

        let mut bad_art = good.clone();
        bad_art.sig_policy.min_bands = 5;
        assert_eq!(bad_art.encode(), Err(CalibrationError::Malformed));
        let mut bad_art = good.clone();
        bad_art.sig_policy.max_hamming = 33;
        assert_eq!(bad_art.encode(), Err(CalibrationError::Malformed));
        let mut bad_art = good.clone();
        bad_art.steer_max_rad = -0.1;
        assert_eq!(bad_art.encode(), Err(CalibrationError::Malformed));
        let mut bad_art = good.clone();
        bad_art.lane_steering[0][0] = i8::MIN;
        assert_eq!(bad_art.encode(), Err(CalibrationError::Malformed));
        let mut bad_art = good.clone();
        bad_art.fingerprint.activation_dim = 0;
        assert_eq!(bad_art.encode(), Err(CalibrationError::Malformed));

        // Security section hole closure: CRC-only decode MUST reject 0xFF01/0xFF02 fail-closed,
        // while decode_verified validates hash, signature, PQ Exterior, weak key, and policy.
        struct CalibTestPort;
        impl DigestPort for CalibTestPort {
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
                let mut acc = 0xCAFE_BABEu32;
                for &c in chunks {
                    acc ^= compute_crc32_ieee(c);
                }
                out[..need].fill(0);
                out[..4].copy_from_slice(&acc.to_le_bytes());
                out[4] = scheme.code();
                Ok(need)
            }
        }
        impl SignatureVerifierPort for CalibTestPort {
            fn validate_public_key(
                &self,
                scheme: SigScheme,
                public_key: &[u8],
            ) -> Result<(), CoreCryptoError> {
                if public_key.len() != scheme.public_key_len() || public_key.iter().all(|&b| b == 0)
                {
                    return Err(CoreCryptoError::InvalidKey);
                }
                Ok(())
            }
            fn verify_strict(
                &self,
                scheme: SigScheme,
                public_key: &[u8],
                message: &[u8],
                signature: &[u8],
            ) -> Result<(), CoreCryptoError> {
                self.validate_public_key(scheme, public_key)?;
                if signature.len() != scheme.signature_len() {
                    return Err(CoreCryptoError::InvalidLength);
                }
                let expected = compute_crc32_ieee(message).to_le_bytes();
                if signature[..4] != expected || signature[4] != public_key[0] {
                    return Err(CoreCryptoError::SignatureVerificationFailed);
                }
                Ok(())
            }
        }

        let pk = [0x33u8; 32];
        let signed_bytes = good
            .encode_sealed(
                &CalibTestPort,
                Some((SigScheme::Ed25519, |msg: &[u8]| {
                    let mut sig = vec![0u8; 64];
                    sig[..4].copy_from_slice(&compute_crc32_ieee(msg).to_le_bytes());
                    sig[4] = pk[0];
                    Ok(sig)
                })),
            )
            .expect("encode_sealed signed");

        // 1. CRC-only decode MUST NOT silently accept 0xFF01/0xFF02.
        assert_eq!(
            CalibrationProfile::decode(&signed_bytes, &fp),
            Err(CalibrationError::IntegrityVerificationRequired)
        );

        // 2. Verified decode succeeds under RequireSignature and RequireContentHash.
        let dec_signed = CalibrationProfile::decode_verified(
            Unclassified::new(&signed_bytes),
            &fp,
            CalibrationIntegrityPolicy::RequireSignature {
                scheme: SigScheme::Ed25519,
                public_key: &pk,
            },
            &CalibTestPort,
            Some(&CalibTestPort),
        )
        .expect("decode_verified signed");
        assert_eq!(dec_signed, good);

        // 3. Wrong key / weak key / missing sig verifier fail closed.
        let wrong_pk = [0x44u8; 32];
        assert_eq!(
            CalibrationProfile::decode_verified(
                Unclassified::new(&signed_bytes),
                &fp,
                CalibrationIntegrityPolicy::RequireSignature {
                    scheme: SigScheme::Ed25519,
                    public_key: &wrong_pk,
                },
                &CalibTestPort,
                Some(&CalibTestPort),
            ),
            Err(CalibrationError::SignatureVerificationFailed)
        );
        assert_eq!(
            CalibrationProfile::decode_verified(
                Unclassified::new(&signed_bytes),
                &fp,
                CalibrationIntegrityPolicy::RequireSignature {
                    scheme: SigScheme::Ed25519,
                    public_key: &[0u8; 32],
                },
                &CalibTestPort,
                Some(&CalibTestPort),
            ),
            Err(CalibrationError::InvalidKey)
        );

        // 4. Unsigned container fails RequireContentHash with PolicyRequirementUnmet.
        let unsigned = good.encode().expect("unsigned");
        assert_eq!(
            CalibrationProfile::decode_verified(
                Unclassified::new(&unsigned),
                &fp,
                CalibrationIntegrityPolicy::RequireContentHash,
                &CalibTestPort,
                None,
            ),
            Err(CalibrationError::PolicyRequirementUnmet)
        );

        // 5. Tampered 0xFF01 digest with recomputed CRC32 fails with ContentHashMismatch.
        let bad_hash_env = encode_v1_crypto_frame(HashScheme::Blake3.code(), &[0xEEu8; 32]);
        let mut bad_hash_secs: Vec<SectionInput<'_>> = payloads
            .iter()
            .map(|(k, p)| SectionInput {
                kind: *k,
                flags: 0,
                payload: p,
            })
            .collect();
        bad_hash_secs.push(SectionInput {
            kind: SECTION_KIND_CONTENT_HASH,
            flags: 0,
            payload: &bad_hash_env,
        });
        let mut bh_buf = vec![0u8; required_container_len(&bad_hash_secs).unwrap()];
        let bh_n = encode_container(
            CONTAINER_PROFILE_CACHE,
            CONTAINER_FLAG_COMPILED_CACHE | CONTAINER_FLAG_LOCAL,
            fp.crc32(),
            CONTAINER_DOMAIN_TAG_CORE,
            &bad_hash_secs,
            &mut bh_buf,
        )
        .unwrap();
        assert_eq!(
            CalibrationProfile::decode(&bh_buf[..bh_n], &fp),
            Err(CalibrationError::IntegrityVerificationRequired)
        );
        assert_eq!(
            CalibrationProfile::decode_verified(
                Unclassified::new(&bh_buf[..bh_n]),
                &fp,
                CalibrationIntegrityPolicy::AllowUnsigned,
                &CalibTestPort,
                None,
            ),
            Err(CalibrationError::ContentHashMismatch)
        );

        // 6. Standalone 0xFF02 without 0xFF01 -> SignatureWithoutContentHash.
        let standalone_sig = encode_v1_crypto_frame(SigScheme::Ed25519.code(), &[0xAAu8; 64]);
        let mut sig_only_secs: Vec<SectionInput<'_>> = payloads
            .iter()
            .map(|(k, p)| SectionInput {
                kind: *k,
                flags: 0,
                payload: p,
            })
            .collect();
        sig_only_secs.push(SectionInput {
            kind: SECTION_KIND_SIGNATURE,
            flags: 0,
            payload: &standalone_sig,
        });
        let mut so_buf = vec![0u8; required_container_len(&sig_only_secs).unwrap()];
        let so_n = encode_container(
            CONTAINER_PROFILE_CACHE,
            CONTAINER_FLAG_COMPILED_CACHE | CONTAINER_FLAG_LOCAL,
            fp.crc32(),
            CONTAINER_DOMAIN_TAG_CORE,
            &sig_only_secs,
            &mut so_buf,
        )
        .unwrap();
        assert_eq!(
            CalibrationProfile::decode_verified(
                Unclassified::new(&so_buf[..so_n]),
                &fp,
                CalibrationIntegrityPolicy::AllowUnsigned,
                &CalibTestPort,
                None,
            ),
            Err(CalibrationError::SignatureWithoutContentHash)
        );

        // 7. Unknown future PQ hash scheme (0x81) -> UnsupportedCryptoScheme(0x81).
        let pq_hash = encode_v1_crypto_frame(0x81, &[0x55u8; 48]);
        let mut pq_secs: Vec<SectionInput<'_>> = payloads
            .iter()
            .map(|(k, p)| SectionInput {
                kind: *k,
                flags: 0,
                payload: p,
            })
            .collect();
        pq_secs.push(SectionInput {
            kind: SECTION_KIND_CONTENT_HASH,
            flags: 0,
            payload: &pq_hash,
        });
        let mut pq_buf = vec![0u8; required_container_len(&pq_secs).unwrap()];
        let pq_n = encode_container(
            CONTAINER_PROFILE_CACHE,
            CONTAINER_FLAG_COMPILED_CACHE | CONTAINER_FLAG_LOCAL,
            fp.crc32(),
            CONTAINER_DOMAIN_TAG_CORE,
            &pq_secs,
            &mut pq_buf,
        )
        .unwrap();
        assert_eq!(
            CalibrationProfile::decode_verified(
                Unclassified::new(&pq_buf[..pq_n]),
                &fp,
                CalibrationIntegrityPolicy::RequireContentHash,
                &CalibTestPort,
                None,
            ),
            Err(CalibrationError::UnsupportedCryptoScheme(0x81))
        );
    }
}
