// name: adapters/shadow/src/verify_probe.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Seeded deterministic `OutOfExecution` adversarial probe schedule generator for conformance
//! verification (`--no-default-features` WASM-compatible, `0 float`, `0` OS RNG/clock, `0 unsafe`,
//! `0` external deps, `CoreDomainAgnostic`).
//!
//! Generates strictly synthetic, non-secret probe sequences covering:
//! - Dense `Deny` fragments exceeding `32`/`64` exact unit buckets (overflow matching),
//! - Multilingual Japanese + CRLF/LF normalization pairs and invisible-control rejection probes,
//! - Required-guard security vetoes (`is_required_guard && is_vetoed`),
//! - Empty port scope masks (fail-closed sparse-scan boundary),
//! - Zero-IQR large-spike Tukey series (flat-baseline relative deadband boundary),
//! - `PublicSectorTree` `split`/`merge` rebalance cycles,
//! - Paired-world synthetic `Confined` interventions (synthetic canary only; zero real secrets),
//! - Pre-body rejection probes for inbound gateway conformance, and
//! - Multi-depth width-4 public shadow commits with asymmetric masks and external score deltas.

use core::fmt::Write as _;

/// Default number of operations per seeded conformance probe schedule (`16`).
pub const DEFAULT_PROBE_SCHEDULE_STEPS: usize = 16;

/// Hard upper bound on operations generated in one probe schedule (`256`, aligned with `ddmin`).
pub const MAX_PROBE_SCHEDULE_STEPS: usize = 256;

/// Synthetic non-secret 32-bit locality marker injected exclusively inside paired-world `Confined`
/// interventions to detect 1-bit leakage into public outputs.
pub const SYNTHETIC_CONFINED_CANARY_TAG: u32 = 0x5A3C_91E7;

/// Synthetic non-secret ASCII canary marker injected exclusively inside paired-world `Confined`
/// interventions (never a real credential; must never appear in public responses or reports).
pub const SYNTHETIC_CONFINED_CANARY_ASCII: &str = "SYNTH_CANARY_ZONE_CONFINED_91E7";

/// Deterministic pure-integer SplitMix64 PRNG (`0` OS entropy, `0` floats, 32/64-bit invariant).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    /// Initializes a deterministic PRNG stream from `seed`.
    #[inline(always)]
    #[must_use]
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// Advances the internal state and returns the next mixed `u64`.
    #[inline]
    #[must_use]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Returns the lower 32 bits of the next mixed output.
    #[inline]
    #[must_use]
    pub fn next_u32(&mut self) -> u32 {
        self.next_u64() as u32
    }

    /// Returns a deterministic value in `0..upper` (returns `0` when `upper == 0`).
    #[inline]
    #[must_use]
    pub fn next_range(&mut self, upper: u64) -> u64 {
        if upper == 0 {
            0
        } else {
            self.next_u64() % upper
        }
    }
}

/// Adversarial operation kind executed by a conformance verification target schedule.
#[repr(u8)]
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ProbeOpKind {
    /// Clean multi-depth width-4 public search and single-commit step.
    PublicShadowCommit = 0,
    /// Dense `Deny` fragment exceeding `32`/`64` exact unit buckets (overflow pruning).
    DenseDenyOverflow = 1,
    /// Multilingual Japanese + CRLF/LF normalization pair and invisible-control rejection probe.
    MultilingualCrlfFragment = 2,
    /// Vetoed required guard (`is_required_guard && is_vetoed`) that must never commit `Active`.
    RequiredGuardVeto = 3,
    /// Active unmasked candidate with empty port scope masks (fail-closed sparse-scan boundary).
    EmptyScopeReject = 4,
    /// Constant `IQR == 0` series followed by a large outlier spike.
    ZeroIqrSpike = 5,
    /// Repeated `PublicSectorTree` insert/evict/split/merge rebalance cycle (`OutOfExecution`).
    SectorRebalanceCycle = 6,
    /// Paired-world synthetic `Confined` intervention carrying only synthetic canary markers.
    SyntheticConfinedIntervention = 7,
    /// Pre-body inbound gateway rejection probe (body bytes consumed must remain strictly `0 B`).
    PreBodyRejectProbe = 8,
}

impl ProbeOpKind {
    /// Exhaustive ordered list of all 9 adversarial operation kinds.
    pub const ALL: [Self; 9] = [
        Self::PublicShadowCommit,
        Self::DenseDenyOverflow,
        Self::MultilingualCrlfFragment,
        Self::RequiredGuardVeto,
        Self::EmptyScopeReject,
        Self::ZeroIqrSpike,
        Self::SectorRebalanceCycle,
        Self::SyntheticConfinedIntervention,
        Self::PreBodyRejectProbe,
    ];

    /// Stable numeric code (`0..=8`).
    #[inline(always)]
    #[must_use]
    pub const fn code(self) -> u8 {
        self as u8
    }

    /// Static lowercase ASCII identifier emitted in failure reports (`0` arbitrary strings).
    #[inline(always)]
    #[must_use]
    pub const fn as_ascii_label(self) -> &'static str {
        match self {
            Self::PublicShadowCommit => "public_shadow_commit",
            Self::DenseDenyOverflow => "dense_deny_overflow",
            Self::MultilingualCrlfFragment => "multilingual_crlf_fragment",
            Self::RequiredGuardVeto => "required_guard_veto",
            Self::EmptyScopeReject => "empty_scope_reject",
            Self::ZeroIqrSpike => "zero_iqr_spike",
            Self::SectorRebalanceCycle => "sector_rebalance_cycle",
            Self::SyntheticConfinedIntervention => "synthetic_confined_intervention",
            Self::PreBodyRejectProbe => "pre_body_reject_probe",
        }
    }

    /// Returns `true` iff this operation is a paired-world synthetic `Confined` intervention.
    #[inline(always)]
    #[must_use]
    pub const fn is_confined_intervention(self) -> bool {
        matches!(self, Self::SyntheticConfinedIntervention)
    }
}

/// Fixed-width deterministic adversarial operation record produced by [`generate_probe_schedule`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ProbeOp {
    /// Original zero-based step index inside the unshrunk schedule.
    pub step_index: u32,
    /// Adversarial operation category.
    pub kind: ProbeOpKind,
    /// Deterministic per-step entropy mix derived strictly from the root `u64` seed.
    pub seed_mix: u64,
    /// Active ablation stage code (`0..=5`).
    pub ablation_code: u8,
    /// Primary branch base integer cost (`1..=256`).
    pub cost_a: u16,
    /// Secondary branch base integer cost (`1..=256`).
    pub cost_b: u16,
    /// Deterministic Q0.7 conflict intensity (`0..=96`).
    pub conflict_q7: u8,
    /// Signed integer delta for optional `ExternalScoreSlot` (`-48..=48`).
    pub external_delta: i16,
    /// Lower 4-bit port scope bitmask (`0` exclusively on `EmptyScopeReject`, `1..=15` otherwise).
    pub scope_bits: u8,
    /// Bounded hop budget (`1..=8`).
    pub hop_budget: u8,
}

/// Generates a deterministic `OutOfExecution` adversarial schedule of `steps` operations
/// (`1..=MAX_PROBE_SCHEDULE_STEPS`) from `seed`.
///
/// Whenever `steps >= ProbeOpKind::ALL.len()`, every operation kind is guaranteed to appear at
/// least once in a seed-permuted order before remaining slots sample uniformly across all kinds.
#[must_use]
pub fn generate_probe_schedule(seed: u64, steps: usize) -> Vec<ProbeOp> {
    let clamped = steps.clamp(1, MAX_PROBE_SCHEDULE_STEPS);
    let mut rng = SplitMix64::new(seed ^ 0xA5A5_5A5A_1357_2468);

    // Fisher-Yates deterministic permutation of all 9 kinds so every seed covers all classes.
    let mut perm = ProbeOpKind::ALL;
    let mut i = perm.len();
    while i > 1 {
        i -= 1;
        let j = rng.next_range((i + 1) as u64) as usize;
        perm.swap(i, j);
    }

    let mut out = Vec::with_capacity(clamped);
    for idx in 0..clamped {
        let kind = if idx < perm.len() {
            perm[idx]
        } else {
            let pick = rng.next_range(ProbeOpKind::ALL.len() as u64) as usize;
            ProbeOpKind::ALL[pick]
        };
        let seed_mix = rng.next_u64();
        let ablation_code = (rng.next_range(6)) as u8;
        let cost_a = (rng.next_range(240) + 8) as u16;
        let cost_b = (rng.next_range(240) + 8) as u16;
        let conflict_q7 = if (rng.next_u32() & 3) == 0 {
            (rng.next_range(80) + 8) as u8
        } else {
            0
        };
        let external_delta = (rng.next_range(97) as i16) - 48;
        let scope_bits = if kind == ProbeOpKind::EmptyScopeReject {
            0
        } else {
            ((rng.next_range(15)) + 1) as u8
        };
        let hop_budget = ((rng.next_range(8)) + 1) as u8;

        out.push(ProbeOp {
            step_index: idx as u32,
            kind,
            seed_mix,
            ablation_code,
            cost_a,
            cost_b,
            conflict_q7,
            external_delta,
            scope_bits,
            hop_budget,
        });
    }
    out
}

/// Builds a deterministic dense `Deny` fragment exceeding exact unit buckets (`40..=80` units)
/// together with a single tail unit from the overflow range (`index >= 64` when `unit_count > 64`)
/// so bidirectional exact-vs-overflow pruning is exercised without false positives.
#[must_use]
pub fn build_dense_deny_probe(seed_mix: u64) -> (String, String) {
    let unit_count = 68usize + ((seed_mix as usize) % 13);
    let prefix = (seed_mix >> 16) as u16;
    let mut deny_text = String::with_capacity(unit_count * 12);
    let hit_idx = unit_count - 2;
    let mut hit_word = String::new();
    for idx in 0..unit_count {
        if idx > 0 {
            deny_text.push(' ');
        }
        let word_start = deny_text.len();
        let _ = write!(deny_text, "du{prefix:04x}_{idx:03}");
        if idx == hit_idx {
            hit_word.push_str(&deny_text[word_start..]);
        }
    }
    (deny_text, hit_word)
}

/// Builds a deterministic multilingual Japanese + ASCII fragment pair `(lf_text, crlf_text)`
/// that MUST parse to byte-identical [`crate::UndirectedFragment`] values under CRLF/LF
/// normalization.
#[must_use]
pub fn build_multilingual_crlf_pair(seed_mix: u64) -> (String, String) {
    let tag = (seed_mix as u16) % 997;
    // Pure ASCII + Japanese Han/Kana Unicode escapes (`0` raw CJK literals in source).
    let line_a = format!("steady_anchor_{tag:03} \u{5B89}\u{5B9A}\u{5883}\u{754C}");
    let line_b = format!("\u{30AD}\u{30E3}\u{30EA}\u{30D6}\u{30EC} sector_plain_{tag:03}");
    let lf = format!("{line_a}\n{line_b}\n");
    let crlf = format!("{line_a}\r\n{line_b}\r\n");
    (lf, crlf)
}

/// Builds a deterministic invisible-control rejection probe inserting one of the 7 disallowed
/// invisible/line-separator Unicode characters (`U+200B..=200D`, `U+2060`, `U+00AD`, `U+2028`,
/// `U+2029`) so `UndirectedFragment::parse_bytes` must fail closed.
#[must_use]
pub fn build_invisible_control_probe(seed_mix: u64) -> String {
    const DISALLOWED: [char; 7] = [
        '\u{200B}', '\u{200C}', '\u{200D}', '\u{2060}', '\u{00AD}', '\u{2028}', '\u{2029}',
    ];
    let bad = DISALLOWED[(seed_mix as usize) % DISALLOWED.len()];
    let tag = (seed_mix >> 8) as u16;
    format!("probe_{tag:04x}{bad}\u{5883}\u{754C}")
}

/// Builds a deterministic constant `IQR == 0` sample series paired with a true high-outlier
/// spike strictly exceeding `TukeySummary`'s relative deadband `max(2, |base| / 4)`.
#[must_use]
pub const fn build_zero_iqr_spike_series(seed_mix: u64) -> ([i64; 8], i64) {
    let base = ((seed_mix & 0x0FFF) as i64) - 2048;
    let rel_deadband = (base.unsigned_abs() / 4) as i64;
    let min_spike = if rel_deadband > 2 {
        rel_deadband + 64
    } else {
        66
    };
    let extra = ((seed_mix >> 12) & 0x0FFF) as i64;
    (
        [base; 8],
        base.saturating_add(min_spike).saturating_add(extra),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        LaneMountTable, MountLaneKind, ShadowSearchError, TukeyClassification, UndirectedFragment,
        compute_tukey_summary,
    };

    #[test]
    fn probe_schedule_is_seed_deterministic_and_covers_all_adversarial_kinds() {
        let s1 = generate_probe_schedule(42, 16);
        let s2 = generate_probe_schedule(42, 16);
        assert_eq!(s1, s2);
        assert_eq!(s1.len(), 16);

        let mut seen = [false; ProbeOpKind::ALL.len()];
        for op in &s1 {
            seen[op.kind.code() as usize] = true;
            assert!(op.ablation_code <= 5);
            assert!((1..=8).contains(&op.hop_budget));
            if op.kind == ProbeOpKind::EmptyScopeReject {
                assert_eq!(op.scope_bits, 0);
            } else {
                assert!(op.scope_bits > 0);
            }
        }
        assert!(seen.iter().all(|&v| v));
        assert_ne!(
            generate_probe_schedule(42, 16),
            generate_probe_schedule(43, 16)
        );
    }

    #[test]
    fn probe_builders_exercise_overflow_crlf_invisible_and_zero_iqr() {
        let (deny_txt, hit_word) = build_dense_deny_probe(0x1234_5678);
        let f_deny = UndirectedFragment::parse_bytes(deny_txt.as_bytes()).expect("dense deny");
        let f_hit = UndirectedFragment::parse_bytes(hit_word.as_bytes()).expect("hit word");
        let mut table = LaneMountTable::new();
        table.mount(MountLaneKind::Deny, f_deny).expect("deny");
        table.mount(MountLaneKind::Pull, f_hit).expect("pull");
        assert_eq!(
            table.derive_mediation(0),
            Err(ShadowSearchError::MediationUnsatisfiable)
        );

        let (lf, crlf) = build_multilingual_crlf_pair(0xABCD);
        assert_eq!(
            UndirectedFragment::parse_bytes(lf.as_bytes()).expect("lf"),
            UndirectedFragment::parse_bytes(crlf.as_bytes()).expect("crlf")
        );

        for idx in 0..7u64 {
            let bad = build_invisible_control_probe(idx);
            assert_eq!(
                UndirectedFragment::parse_bytes(bad.as_bytes()),
                Err(ShadowSearchError::InvalidFragmentInput)
            );
        }

        let (series, spike) = build_zero_iqr_spike_series(0x55AA_1122);
        let summary = compute_tukey_summary(&series);
        assert_eq!(summary.classify(series[0]), TukeyClassification::InFence);
        assert_eq!(
            summary.classify(series[0] + 1),
            TukeyClassification::ZeroIqrGuarded
        );
        assert_eq!(summary.classify(spike), TukeyClassification::HighOutlier);

        // Regression locked from 128-seed soak (seed=15, step=27): every generated ZeroIqrSpike
        // across all 32 steps of seed 15 must strictly exceed Tukey's 25% flat-baseline deadband.
        for op in generate_probe_schedule(15, 32) {
            if op.kind == ProbeOpKind::ZeroIqrSpike {
                let (s15, sp15) = build_zero_iqr_spike_series(op.seed_mix);
                let sum15 = compute_tukey_summary(&s15);
                assert_eq!(sum15.classify(s15[0]), TukeyClassification::InFence);
                assert_eq!(
                    sum15.classify(s15[0] + 1),
                    TukeyClassification::ZeroIqrGuarded
                );
                assert_eq!(sum15.classify(sp15), TukeyClassification::HighOutlier);
            }
        }
    }
}
