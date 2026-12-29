// name: adapters/llm/src/wire_controls.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Validated completion control types ([`StopSequences`], [`GbnfGrammar`], [`GuidedPrefill`])
//! and boundary control-token stitching checks (`0 std::net`, `0 std::fs`, `0 unsafe`, WASM).

use liminika_liminal::{
    POLICY_TAG_LOCAL_ONLY, POLICY_TAG_SECRET, POLICY_TAG_UNTRUSTED_IN, PolicyTag,
    RESTRICT_LOCAL_ONLY, RESTRICT_NO_EGRESS, ScrubBytesGuard, restrict_blocks_egress,
};

use crate::confinement::PublicText;
use crate::wire_error::WireProtocolError;

/// Hard maximum number of stop sequences permitted per completion request (`8`).
pub const MAX_STOP_SEQUENCES: usize = 8;

/// Hard maximum UTF-8 byte length for each stop sequence (`128 B`).
pub const MAX_STOP_SEQUENCE_BYTES: usize = 128;

/// Hard maximum UTF-8 byte length for a GBNF grammar string (`16 KiB`).
pub const MAX_GRAMMAR_BYTES: usize = 16_384;

/// Hard maximum UTF-8 byte length for an internal-origin [`GuidedPrefill`] (`1 KiB`).
pub const MAX_GUIDED_PREFILL_BYTES: usize = 1_024;

/// Maximum UTF-8 bytes inspected on each side of the `user_text` + `guided_prefill` boundary
/// window when checking for stitched chat-template control tokens (`32 B + 32 B = 64 B`).
const STITCH_WINDOW_HALF_BYTES: usize = 32;

const FORBIDDEN_CHAT_CONTROL_TOKENS: &[&str] = &[
    "<|",
    "|>",
    "<\u{FF5C}",
    "\u{FF5C}>",
    "[inst]",
    "[/inst]",
    "<<sys>>",
    "<</sys>>",
    "<s>",
    "</s>",
    "<bos>",
    "<eos>",
    "<start_of_turn>",
    "<end_of_turn>",
];

#[inline(always)]
const fn is_forbidden_invisible_or_bidi(ch: char) -> bool {
    matches!(
        ch as u32,
        0x0080..=0x009F
            | 0x00AD
            | 0x061C
            | 0x200B..=0x200F
            | 0x2028..=0x202E
            | 0x2060
            | 0x2066..=0x2069
            | 0xFEFF
            | 0xE0000..=0xE007F
    )
}

fn has_disallowed_control_or_bidi(s: &str, allow_cr: bool) -> bool {
    for &b in s.as_bytes() {
        let allowed_ctrl = b == b'\n' || b == b'\t' || (allow_cr && b == b'\r');
        if b == 0 || b == 0x7F || (b < 0x20 && !allowed_ctrl) {
            return true;
        }
    }
    s.chars().any(is_forbidden_invisible_or_bidi)
}

fn contains_ascii_case_insensitive(haystack: &str, needle_lower: &str) -> bool {
    let h = haystack.as_bytes();
    let n = needle_lower.as_bytes();
    if n.is_empty() || h.len() < n.len() {
        return false;
    }
    h.windows(n.len()).any(|w| {
        w.iter()
            .zip(n.iter())
            .all(|(&a, &b)| a.to_ascii_lowercase() == b)
    })
}

fn contains_forbidden_chat_control_token(s: &str) -> bool {
    FORBIDDEN_CHAT_CONTROL_TOKENS
        .iter()
        .any(|tok| contains_ascii_case_insensitive(s, tok))
}

fn validate_guided_prefill_text(raw: &str) -> Result<(), WireProtocolError> {
    if raw.is_empty()
        || raw.len() > MAX_GUIDED_PREFILL_BYTES
        || has_disallowed_control_or_bidi(raw, false)
    {
        return Err(WireProtocolError::InvalidRequest);
    }
    if contains_forbidden_chat_control_token(raw) {
        return Err(WireProtocolError::InvalidRequest);
    }
    Ok(())
}

fn contains_boundary_crossing_control_token(combined: &str, boundary: usize) -> bool {
    let h = combined.as_bytes();
    for &tok in FORBIDDEN_CHAT_CONTROL_TOKENS {
        let n = tok.as_bytes();
        if n.len() < 2 || h.len() < n.len() {
            continue;
        }
        let min_start = boundary.saturating_sub(n.len() - 1);
        let max_start = boundary.saturating_sub(1).min(h.len() - n.len());
        if min_start > max_start {
            continue;
        }
        for start in min_start..=max_start {
            if start < boundary
                && start + n.len() > boundary
                && h[start..start + n.len()].eq_ignore_ascii_case(n)
            {
                return true;
            }
        }
    }
    false
}

#[inline]
fn utf8_tail_slice(s: &str, max_bytes: usize) -> &[u8] {
    let mut start = s.len().saturating_sub(max_bytes);
    while start < s.len() && !s.is_char_boundary(start) {
        start += 1;
    }
    &s.as_bytes()[start..]
}

#[inline]
fn utf8_head_slice(s: &str, max_bytes: usize) -> &[u8] {
    let mut end = s.len().min(max_bytes);
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    &s.as_bytes()[..end]
}

/// Validates that concatenating `user_text` immediately before `prefill` cannot stitch a
/// chat-template control token across the `<= 32 B` boundary window (stack-allocated, zero heap
/// allocations, RAII drop-scrubbed via [`ScrubBytesGuard`] so confined tails leave no residue).
pub(crate) fn validate_user_prefill_stitching(
    user_text: &str,
    prefill: &str,
) -> Result<(), WireProtocolError> {
    if user_text.is_empty() || prefill.is_empty() {
        return Ok(());
    }
    let tail = utf8_tail_slice(user_text, STITCH_WINDOW_HALF_BYTES);
    let head = utf8_head_slice(prefill, STITCH_WINDOW_HALF_BYTES);
    let mut window = ScrubBytesGuard::<{ STITCH_WINDOW_HALF_BYTES * 2 }>::zeroed();
    let total = tail.len() + head.len();
    let boundary = tail.len();
    let buf = window.as_mut_array();
    buf[..boundary].copy_from_slice(tail);
    buf[boundary..total].copy_from_slice(head);
    let stitched = core::str::from_utf8(&buf[..total])
        .map(|s| contains_boundary_crossing_control_token(s, boundary))
        .unwrap_or(true);
    if stitched {
        return Err(WireProtocolError::InvalidRequest);
    }
    Ok(())
}

/// Validates a model-generated partial prefix before concatenating it onto `base_user_prompt`
/// (and optional `guided_prefill`) during `/completion` `AppendPartialPrefix` rewinds.
///
/// Rejects NUL, CR, non-tab/LF control characters, invisible controls, BiDi overrides, BOM,
/// embedded chat-template control tokens across the entire `partial_prefix`, and 2-way or 3-way
/// boundary-crossing control tokens stitched across
/// `base_user_prompt | guided_prefill | partial_prefix`.
///
/// # Errors
/// Returns [`WireProtocolError::InvalidRequest`] if any forbidden control token or stitching
/// boundary violation is detected.
pub fn validate_appended_partial_prefix(
    base_user_prompt: &str,
    guided_prefill: Option<&str>,
    partial_prefix: &str,
) -> Result<(), WireProtocolError> {
    if partial_prefix.is_empty() {
        return Ok(());
    }
    if has_disallowed_control_or_bidi(partial_prefix, false)
        || contains_forbidden_chat_control_token(partial_prefix)
    {
        return Err(WireProtocolError::InvalidRequest);
    }
    match guided_prefill {
        Some(gp) if !gp.is_empty() => {
            if gp.len() <= STITCH_WINDOW_HALF_BYTES {
                let tail = utf8_tail_slice(base_user_prompt, STITCH_WINDOW_HALF_BYTES);
                let gp_bytes = gp.as_bytes();
                let head = utf8_head_slice(partial_prefix, STITCH_WINDOW_HALF_BYTES);
                let mut window = ScrubBytesGuard::<{ STITCH_WINDOW_HALF_BYTES * 3 }>::zeroed();
                let b1 = tail.len();
                let b2 = b1 + gp_bytes.len();
                let total = b2 + head.len();
                let buf = window.as_mut_array();
                buf[..b1].copy_from_slice(tail);
                buf[b1..b2].copy_from_slice(gp_bytes);
                buf[b2..total].copy_from_slice(head);
                let stitched = core::str::from_utf8(&buf[..total])
                    .map(|s| {
                        (b1 > 0 && contains_boundary_crossing_control_token(s, b1))
                            || contains_boundary_crossing_control_token(s, b2)
                    })
                    .unwrap_or(true);
                if stitched {
                    return Err(WireProtocolError::InvalidRequest);
                }
                Ok(())
            } else {
                validate_user_prefill_stitching(base_user_prompt, gp)?;
                validate_user_prefill_stitching(gp, partial_prefix)
            }
        }
        _ => validate_user_prefill_stitching(base_user_prompt, partial_prefix),
    }
}

/// Bounded, validated list of completion stop sequences (`<= MAX_STOP_SEQUENCES`, each
/// `1..=MAX_STOP_SEQUENCE_BYTES` bytes, rejecting empty entries, NUL, CR, non-tab/LF ASCII/C1
/// control bytes, invisible controls, BiDi overrides, and BOM).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct StopSequences {
    items: Vec<String>,
}

impl StopSequences {
    /// Validates and constructs a bounded [`StopSequences`] list.
    ///
    /// # Errors
    /// Returns [`WireProtocolError::InvalidRequest`] if the sequence count exceeds
    /// [`MAX_STOP_SEQUENCES`], any entry is empty or exceeds [`MAX_STOP_SEQUENCE_BYTES`], or any
    /// entry contains NUL, CR, disallowed control bytes, invisible controls, BiDi overrides, or
    /// BOM.
    pub fn try_new<I, S>(items: I) -> Result<Self, WireProtocolError>
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        let mut out = Vec::new();
        for item in items {
            if out.len() >= MAX_STOP_SEQUENCES {
                return Err(WireProtocolError::InvalidRequest);
            }
            let s = item.into();
            if s.is_empty()
                || s.len() > MAX_STOP_SEQUENCE_BYTES
                || has_disallowed_control_or_bidi(&s, false)
            {
                return Err(WireProtocolError::InvalidRequest);
            }
            out.push(s);
        }
        Ok(Self { items: out })
    }

    /// Borrows the validated stop sequences in insertion order.
    #[inline]
    #[must_use]
    pub fn as_slice(&self) -> &[String] {
        &self.items
    }

    /// Returns the number of configured stop sequences (`0..=MAX_STOP_SEQUENCES`).
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.items.len()
    }

    /// Returns `true` when zero stop sequences are configured.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }
}

/// Bounded, validated GBNF grammar payload for `/completion` or `/v1/chat/completions`
/// constrained decoding (`1..=MAX_GRAMMAR_BYTES`, non-blank, rejecting NUL, disallowed ASCII/C1
/// controls, invisible controls, BiDi, and BOM).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GbnfGrammar {
    source: String,
}

impl GbnfGrammar {
    /// Validates and wraps a GBNF grammar string.
    ///
    /// # Errors
    /// Returns [`WireProtocolError::InvalidRequest`] if `raw` is empty/whitespace-only, exceeds
    /// [`MAX_GRAMMAR_BYTES`], or contains NUL, disallowed control bytes, invisible controls, BiDi
    /// overrides, or BOM.
    pub fn try_new(raw: impl Into<String>) -> Result<Self, WireProtocolError> {
        let source = raw.into();
        if source.trim().is_empty()
            || source.len() > MAX_GRAMMAR_BYTES
            || has_disallowed_control_or_bidi(&source, true)
        {
            return Err(WireProtocolError::InvalidRequest);
        }
        Ok(Self { source })
    }

    /// Borrows the validated GBNF grammar source.
    #[inline]
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.source
    }
}

/// Sealed internal-origin guided prefill appended strictly to native `/completion` prompts.
///
/// Rejects struct-literal forging (`E0451`), dynamic runtime borrows via [`Self::from_static`]
/// (`E0597`), [`crate::confinement::ConfinedText`] payloads (`E0308`), untrusted/secret
/// `PolicyTag` provenance, NUL/CR/control/invisible/BiDi bytes, and chat-template control tokens
/// (including fullwidth DeepSeek control delimiters).
///
/// ```compile_fail,E0451
/// use liminika_llm::wire::GuidedPrefill;
///
/// let _forged = GuidedPrefill { text: String::from("Answer: ") };
/// ```
///
/// ```compile_fail,E0597
/// use liminika_llm::wire::GuidedPrefill;
///
/// fn reject_dynamic(external_input: String) {
///     let _ = GuidedPrefill::from_static(external_input.as_str());
/// }
/// ```
///
/// ```compile_fail,E0308
/// use liminika_liminal::PolicyTag;
/// use liminika_llm::confinement::ConfinedText;
/// use liminika_llm::wire::GuidedPrefill;
///
/// let secret = ConfinedText::new("Answer: ");
/// let _ = GuidedPrefill::from_internal_policy(&secret, PolicyTag::NONE, 0);
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GuidedPrefill {
    text: String,
}

impl GuidedPrefill {
    /// Constructs a sealed [`GuidedPrefill`] from a compile-time `'static` internal template.
    ///
    /// # Errors
    /// Returns [`WireProtocolError::InvalidRequest`] if `raw` is empty, exceeds
    /// [`MAX_GUIDED_PREFILL_BYTES`], contains NUL/CR/control/invisible/BiDi/BOM characters, or
    /// embeds a chat-template control token.
    pub fn from_static(raw: &'static str) -> Result<Self, WireProtocolError> {
        validate_guided_prefill_text(raw)?;
        Ok(Self {
            text: raw.to_string(),
        })
    }

    /// Constructs a sealed [`GuidedPrefill`] from a [`PublicText`] accompanied by its `Lv.0`
    /// provenance [`PolicyTag`] and restriction mask, rejecting untrusted ingress and confined
    /// tags fail-closed.
    ///
    /// # Errors
    /// Returns [`WireProtocolError::InvalidRequest`] if `source_tag` carries
    /// `POLICY_TAG_UNTRUSTED_IN`, `POLICY_TAG_SECRET`, or `POLICY_TAG_LOCAL_ONLY`, if
    /// `restrict_mask` blocks egress or marks local-only confinement, or if `prefix` fails
    /// length, control/invisible/BiDi, or chat-template control-token checks.
    pub fn from_internal_policy(
        prefix: &PublicText,
        source_tag: PolicyTag,
        restrict_mask: u8,
    ) -> Result<Self, WireProtocolError> {
        if source_tag.has_any(POLICY_TAG_UNTRUSTED_IN | POLICY_TAG_SECRET | POLICY_TAG_LOCAL_ONLY)
            || restrict_blocks_egress(restrict_mask)
            || (restrict_mask & (RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS)) != 0
        {
            return Err(WireProtocolError::InvalidRequest);
        }
        validate_guided_prefill_text(prefix.as_str())?;
        Ok(Self {
            text: prefix.as_str().to_string(),
        })
    }

    /// Borrows the validated internal guided prefill text.
    #[inline]
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.text
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stitching_check_blocks_boundary_crossing_even_with_decoy_token_in_user_tail() {
        // Decoy `<s>` earlier inside the 32-byte user tail MUST NOT mask `<` + `|im_start`.
        assert_eq!(
            validate_user_prefill_stitching("<s> hello <", "|im_start"),
            Err(WireProtocolError::InvalidRequest)
        );
        // Fullwidth DeepSeek delimiter split across boundary with decoy in tail.
        assert_eq!(
            validate_user_prefill_stitching("<s> tail <", "\u{FF5C}begin"),
            Err(WireProtocolError::InvalidRequest)
        );
        // Non-crossing decoy inside user text alone remains permitted.
        assert_eq!(
            validate_user_prefill_stitching("<s> hello ", "Answer: "),
            Ok(())
        );
    }

    #[test]
    fn appended_partial_prefix_rejects_cr_3way_stitching_and_handles_multibyte_utf8_boundaries() {
        // CR is strictly rejected (matching doc contract).
        assert_eq!(
            validate_appended_partial_prefix("hello ", None, "ok\r\nnext"),
            Err(WireProtocolError::InvalidRequest)
        );
        // 3-way stitched chat control token across base | short guided_prefill | partial_prefix.
        assert_eq!(
            validate_appended_partial_prefix("prompt <start_of_", Some("tu"), "rn> answer"),
            Err(WireProtocolError::InvalidRequest)
        );
        assert_eq!(
            validate_appended_partial_prefix("prompt <", Some("|"), "im_start>"),
            Err(WireProtocolError::InvalidRequest)
        );
        // Control / BiDi character appearing beyond byte 32 of partial_prefix must still fail.
        let deep_bidi = format!("{}safe\u{202E}tail", "a".repeat(48));
        assert_eq!(
            validate_appended_partial_prefix("prompt ", Some("Answer: "), &deep_bidi),
            Err(WireProtocolError::InvalidRequest)
        );
        // Multi-byte UTF-8 chars straddling the 32-byte tail/head cuts must not panic or false-fail.
        let mb_base = format!("{}<start_of_", "\u{6F22}".repeat(12)); // 36 B + 10 B
        assert_eq!(
            validate_appended_partial_prefix(&mb_base, Some("tu"), "rn>\u{1F680}"),
            Err(WireProtocolError::InvalidRequest)
        );
        let mb_clean_base = "\u{6F22}".repeat(15); // 45 B -> 32 B cut lands mid-char
        let mb_clean_partial = format!("{}\u{1F680}ok", "\u{3042}".repeat(15));
        assert_eq!(
            validate_appended_partial_prefix(&mb_clean_base, Some("Answer: "), &mb_clean_partial),
            Ok(())
        );
    }
}
