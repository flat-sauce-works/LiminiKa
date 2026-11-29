// name: src/core/src/liminal/threshold.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Threshold sensitivity functions ($4p(1-p)$) and [`LiminalThresholdState`] (32 B).

#![forbid(unsafe_code)]

use crate::liminal::constants::NUM_LIMINAL_THRESHOLD_CHANNELS;
use crate::liminal::select::branchless_select_u8;

/// Default 32-bit active aperture bitmask for [`LiminalThresholdState`] (`0x0000_FFFF`).
pub const DEFAULT_LIMINAL_APERTURE_MASK: u32 = 0x0000_FFFF;

/// Lower safety floor for dynamically dampened channel aperture gains in Q0.7 (`16`).
pub const MIN_LIMINAL_APERTURE_GAIN_Q7: u8 = 16;

/// Neutral baseline channel aperture gain in Q0.7 (`96`).
pub const BASELINE_LIMINAL_APERTURE_GAIN_Q7: u8 = 96;

/// Evaluates the branchless self-differentiable boundary sensitivity gate $4p(1-p)$ in Q0.7 (`0 fdiv`).
///
/// Vanishes at both ignorance (`p_q7 == 0`) and full saturation (`p_q7 >= 128`), returns `3` at
/// `p_q7 == 127`, and peaks at the transition boundary (`p_q7 == 64`, returning `127`).
#[inline(always)]
#[must_use]
pub const fn sensitivity_4p1mp_q7(p_q7: u8) -> u8 {
    let p = if p_q7 > 128 { 128 } else { p_q7 };
    let prod = (p as u32) * ((128 - p) as u32);
    let scaled = prod >> 5;
    if scaled > 127 { 127 } else { scaled as u8 }
}

/// Evaluates the normalized scalar boundary sensitivity $4p(1-p)$ clamped to $[0.0, 1.0]$.
#[inline(always)]
#[must_use]
pub fn sensitivity_4p1mp_f32(p: f32) -> f32 {
    if !p.is_finite() {
        return 0.0;
    }
    let pc = p.clamp(0.0, 1.0);
    (4.0 * pc * (1.0 - pc)).clamp(0.0, 1.0)
}

/// Dynamic 32-byte (`#[repr(C, align(16))]`) boundary threshold state governing 8 anonymous
/// boundary channels (`0..8`, domain-assigned by upper layers).
#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LiminalThresholdState {
    /// Per-channel boundary threshold floor in Q0.7 (`[8..=120]`): higher values expand the
    /// unobserved exterior for that channel, filtering low-support signals cleanly to `0`.
    pub threshold_floor_q7: [u8; NUM_LIMINAL_THRESHOLD_CHANNELS],
    /// Per-channel aperture opening gain in Q0.7 (`[16..=127]`).
    pub aperture_gain_q7: [u8; NUM_LIMINAL_THRESHOLD_CHANNELS],
    /// Per-channel signed Q7 focal phase offset (`[-127..=127]`).
    pub phase_shift_q7: [i8; NUM_LIMINAL_THRESHOLD_CHANNELS],
    /// Active threshold bitmask reflecting dynamically open vs. collapsed channels.
    pub active_aperture_mask: u32,
    /// Monotonic count of autonomous threshold adaptation cycles applied.
    pub adaptation_epochs: u32,
}

impl Default for LiminalThresholdState {
    #[inline(always)]
    fn default() -> Self {
        Self::new()
    }
}

impl LiminalThresholdState {
    /// Neutral baseline threshold configuration (`32 B`, `#[repr(C, align(16))]`).
    #[inline(always)]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            threshold_floor_q7: [20, 28, 32, 24, 24, 24, 24, 16],
            aperture_gain_q7: [BASELINE_LIMINAL_APERTURE_GAIN_Q7; NUM_LIMINAL_THRESHOLD_CHANNELS],
            phase_shift_q7: [0; NUM_LIMINAL_THRESHOLD_CHANNELS],
            active_aperture_mask: DEFAULT_LIMINAL_APERTURE_MASK,
            adaptation_epochs: 0,
        }
    }

    /// Returns channel `ch`'s normalized boundary threshold floor in `[0.0, 1.0]`.
    #[inline(always)]
    #[must_use]
    pub const fn channel_threshold_floor_f32(&self, ch: usize) -> f32 {
        (self.threshold_floor_q7[ch & (NUM_LIMINAL_THRESHOLD_CHANNELS - 1)] as f32) * (1.0 / 128.0)
    }

    /// Returns channel `ch`'s raw Q0.7 aperture opening gain (`0..=127`).
    #[inline(always)]
    #[must_use]
    pub const fn channel_gain_q7(&self, ch: usize) -> u8 {
        self.aperture_gain_q7[ch & (NUM_LIMINAL_THRESHOLD_CHANNELS - 1)]
    }

    /// Returns channel `ch`'s normalized aperture opening gain in `[0.0, 1.0]`.
    #[inline(always)]
    #[must_use]
    pub const fn channel_gain_f32(&self, ch: usize) -> f32 {
        (self.aperture_gain_q7[ch & (NUM_LIMINAL_THRESHOLD_CHANNELS - 1)] as f32) * (1.0 / 128.0)
    }

    /// Branchlessly dampens unpinned channel aperture gains proportionally to `contraction_q7 / 128`
    /// down to [`MIN_LIMINAL_APERTURE_GAIN_Q7`] (`0 alloc`, `0 fdiv`).
    ///
    /// Strictly leaves all channels set in `pinned_aperture_mask` untouched and acts as a bit-exact
    /// no-op when `contraction_q7 >= 128`.
    #[inline]
    pub const fn dampen_unpinned_gains_branchless(
        &mut self,
        pinned_aperture_mask: u8,
        contraction_q7: u8,
    ) {
        if contraction_q7 >= 128 {
            return;
        }
        let scale = contraction_q7 as u16;
        let mut ch = 0usize;
        while ch < NUM_LIMINAL_THRESHOLD_CHANNELS {
            let is_pinned = (pinned_aperture_mask & (1u8 << ch)) != 0;
            let cur = self.aperture_gain_q7[ch];
            let scaled = (((cur as u16) * scale) >> 7) as u8;
            let floored = branchless_select_u8(
                scaled < MIN_LIMINAL_APERTURE_GAIN_Q7,
                MIN_LIMINAL_APERTURE_GAIN_Q7,
                scaled,
            );
            let clamped = branchless_select_u8(cur < floored, cur, floored);
            self.aperture_gain_q7[ch] = branchless_select_u8(is_pinned, cur, clamped);
            ch += 1;
        }
    }

    /// Branchlessly recovers dampened unpinned channel aperture gains toward
    /// [`BASELINE_LIMINAL_APERTURE_GAIN_Q7`] (`0 alloc`, `0 fdiv`), leaving pinned channels and
    /// channels already at or above baseline untouched.
    #[inline]
    pub const fn recover_unpinned_gains_branchless(
        &mut self,
        pinned_aperture_mask: u8,
        recovery_step_q7: u8,
    ) {
        if recovery_step_q7 == 0 {
            return;
        }
        let mut ch = 0usize;
        while ch < NUM_LIMINAL_THRESHOLD_CHANNELS {
            let is_pinned = (pinned_aperture_mask & (1u8 << ch)) != 0;
            let cur = self.aperture_gain_q7[ch];
            let below_base = cur < BASELINE_LIMINAL_APERTURE_GAIN_Q7;
            let stepped = cur.saturating_add(recovery_step_q7);
            let capped = branchless_select_u8(
                stepped > BASELINE_LIMINAL_APERTURE_GAIN_Q7,
                BASELINE_LIMINAL_APERTURE_GAIN_Q7,
                stepped,
            );
            self.aperture_gain_q7[ch] = branchless_select_u8(!is_pinned & below_base, capped, cur);
            ch += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sensitivity_4p1mp_q7_scale_128_and_channel_accessors() {
        assert_eq!(sensitivity_4p1mp_q7(0), 0);
        assert_eq!(sensitivity_4p1mp_q7(64), 127);
        assert_eq!(sensitivity_4p1mp_q7(127), 3);
        assert_eq!(sensitivity_4p1mp_q7(128), 0);
        assert_eq!(sensitivity_4p1mp_q7(255), 0);

        let mut st = LiminalThresholdState::new();
        st.threshold_floor_q7[1] = 64;
        st.aperture_gain_q7[1] = 96;
        assert!((st.channel_threshold_floor_f32(1) - 0.5).abs() < 1e-6);
        assert!((st.channel_gain_f32(1) - 0.75).abs() < 1e-6);
        assert_eq!(st.channel_gain_q7(1), 96);
    }

    #[test]
    fn test_threshold_anonymous_channels_dampen_recover_and_pin_protection() {
        let mut st = LiminalThresholdState::new();
        let before = st;
        let pinned_mask: u8 = (1 << 0) | (1 << 3);

        // Unit contraction (`128`) is a bit-exact no-op across all 8 anonymous channels.
        st.dampen_unpinned_gains_branchless(pinned_mask, 128);
        assert_eq!(st, before);

        // Repeated breaches dampen unpinned channels to floor `16` while leaving pinned channels untouched.
        for _ in 0..8 {
            st.dampen_unpinned_gains_branchless(pinned_mask, 64);
        }
        assert_eq!(st.channel_gain_q7(0), BASELINE_LIMINAL_APERTURE_GAIN_Q7);
        assert_eq!(st.channel_gain_q7(3), BASELINE_LIMINAL_APERTURE_GAIN_Q7);
        for ch in [1usize, 2, 4, 5, 6, 7] {
            assert_eq!(st.channel_gain_q7(ch), MIN_LIMINAL_APERTURE_GAIN_Q7);
        }

        // Calm recovery restores dampened unpinned channels back to baseline in finite steps.
        for _ in 0..12 {
            st.recover_unpinned_gains_branchless(pinned_mask, 8);
        }
        assert_eq!(
            st.aperture_gain_q7,
            [BASELINE_LIMINAL_APERTURE_GAIN_Q7; NUM_LIMINAL_THRESHOLD_CHANNELS]
        );
    }
}
