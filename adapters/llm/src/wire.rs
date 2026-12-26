// name: adapters/llm/src/wire.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Type-safe request boundaries and RFC 8259 JSON request encoder (`0 std::net`, `0 std::fs`,
//! `0 unsafe`, `0` external deps, WASM-compatible).
//!
//! Enforces compile-time secret confinement right up to the wire serialization boundary:
//! - [`PublicCompletionRequest`] accepts strictly [`PublicText`] and [`PublicPackedContext`].
//! - [`LoopbackConfinedRequest`] requires a validated [`LoopbackTarget`], wraps [`ConfinedText`]
//!   and `LocalInclusive` context, forces `"cache_prompt": false` at the type level, and seals the
//!   encoded JSON inside [`ConfinedWireBody`].
//! - [`ConfinedWireBody`] omits `Deref`, `AsRef<str>`, and `AsRef<[u8]>`, emits constant
//!   `"[REDACTED]"` for both [`core::fmt::Debug`] and [`core::fmt::Display`], and overwrites its
//!   buffer with zeroes on [`Drop`] using `0-unsafe` safe Rust (`core::hint::black_box`).

use core::fmt;
use std::io::Write;

use liminika_liminal::{
    POLICY_TAG_LOCAL_ONLY, POLICY_TAG_SECRET, POLICY_TAG_UNTRUSTED_IN, PolicyTag,
    RESTRICT_LOCAL_ONLY, RESTRICT_NO_EGRESS, restrict_blocks_egress,
};

use crate::confinement::{
    ConfinedText, PublicText, REDACTED_LABEL, scrub_string_capacity, scrub_vec_capacity,
};
use crate::packer::PublicPackedContext;
use crate::wire_error::{HttpError, JsonError, LoopbackTarget, WireDialect, WireProtocolError};

/// Hard maximum number of stop sequences permitted per completion request (`8`).
pub const MAX_STOP_SEQUENCES: usize = 8;

/// Hard maximum UTF-8 byte length for each stop sequence (`128 B`).
pub const MAX_STOP_SEQUENCE_BYTES: usize = 128;

/// Hard maximum UTF-8 byte length for a GBNF grammar string (`16 KiB`).
pub const MAX_GRAMMAR_BYTES: usize = 16_384;

/// Hard maximum UTF-8 byte length for an internal-origin [`GuidedPrefill`] (`1 KiB`).
pub const MAX_GUIDED_PREFILL_BYTES: usize = 1_024;

const FORBIDDEN_CHAT_CONTROL_TOKENS: &[&str] = &[
    "<|",
    "|>",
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
const fn is_forbidden_bidi_or_bom(ch: char) -> bool {
    matches!(
        ch as u32,
        0x0080..=0x009F
            | 0x061C
            | 0x200E..=0x200F
            | 0x202A..=0x202E
            | 0x2066..=0x2069
            | 0xFEFF
    )
}

fn has_disallowed_control_or_bidi(s: &str, allow_cr: bool) -> bool {
    for &b in s.as_bytes() {
        let allowed_ctrl = b == b'\n' || b == b'\t' || (allow_cr && b == b'\r');
        if b == 0 || b == 0x7F || (b < 0x20 && !allowed_ctrl) {
            return true;
        }
    }
    s.chars().any(is_forbidden_bidi_or_bom)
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

fn validate_guided_prefill_text(raw: &str) -> Result<(), WireProtocolError> {
    if raw.is_empty()
        || raw.len() > MAX_GUIDED_PREFILL_BYTES
        || has_disallowed_control_or_bidi(raw, true)
    {
        return Err(WireProtocolError::InvalidRequest);
    }
    if FORBIDDEN_CHAT_CONTROL_TOKENS
        .iter()
        .any(|tok| contains_ascii_case_insensitive(raw, tok))
    {
        return Err(WireProtocolError::InvalidRequest);
    }
    Ok(())
}

/// Bounded, validated list of completion stop sequences (`<= MAX_STOP_SEQUENCES`, each
/// `1..=MAX_STOP_SEQUENCE_BYTES` bytes, rejecting empty entries, NUL, CR, non-tab/LF ASCII/C1
/// control bytes, BiDi overrides, and BOM).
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
    /// entry contains NUL, CR, disallowed control bytes, BiDi overrides, or BOM.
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

/// Bounded, validated GBNF grammar payload for native `/completion` constrained decoding
/// (`1..=MAX_GRAMMAR_BYTES`, non-blank, rejecting NUL, disallowed ASCII/C1 controls, BiDi, BOM).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GbnfGrammar {
    source: String,
}

impl GbnfGrammar {
    /// Validates and wraps a GBNF grammar string.
    ///
    /// # Errors
    /// Returns [`WireProtocolError::InvalidRequest`] if `raw` is empty/whitespace-only, exceeds
    /// [`MAX_GRAMMAR_BYTES`], or contains NUL, disallowed control bytes, BiDi overrides, or BOM.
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
/// (`E0597`), [`ConfinedText`] payloads (`E0308`), untrusted/secret `PolicyTag` provenance,
/// NUL/control/BiDi bytes, and chat-template control tokens.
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
    /// [`MAX_GUIDED_PREFILL_BYTES`], contains NUL/control/BiDi/BOM characters, or embeds a
    /// chat-template control token.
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
    /// length, control/BiDi, or chat-template control-token checks.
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

/// Strictly public completion request accepting only [`PublicText`] and [`PublicPackedContext`].
///
/// A [`ConfinedText`] value cannot be supplied to [`PublicCompletionRequest::new`] at compile time:
///
/// ```compile_fail,E0308
/// use liminika_llm::confinement::{ConfinedText, PublicText};
/// use liminika_llm::wire::PublicCompletionRequest;
/// use liminika_llm::wire_error::{LoopbackTarget, WireDialect};
///
/// let target = LoopbackTarget::ipv4_loopback(8080).unwrap();
/// let secret = ConfinedText::new("top-secret-password");
/// let _req = PublicCompletionRequest::new(
///     target,
///     WireDialect::OpenAiChatCompletions,
///     PublicText::new("local-model"),
///     secret,
/// );
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct PublicCompletionRequest {
    /// Validated numeric loopback target.
    pub target: LoopbackTarget,
    /// Wire dialect (`/completion` or `/v1/chat/completions`).
    pub dialect: WireDialect,
    /// Public model identifier passed to the inference server.
    pub model: PublicText,
    /// Optional public system instruction.
    pub system_prompt: Option<PublicText>,
    /// Public user prompt.
    pub user_prompt: PublicText,
    /// Optional public packed context assembled by `Boundary Budget Packer`.
    pub packed_context: Option<PublicPackedContext>,
    /// Maximum tokens requested for this generation turn (`>= 1`).
    pub max_tokens: u32,
    /// Sampling temperature as finite `f64` (`>= 0.0`).
    pub temperature: f64,
    /// Requested top-K logprob alternatives per token (`0..=20`).
    pub top_logprobs: u8,
    /// Server-side KV prompt-cache preference (forced `false` when KV taint latch is active).
    pub cache_prompt: bool,
    /// Optional explicit server KV slot identifier.
    pub slot_id: Option<u32>,
    /// Optional non-negative `n_keep` token count for native `/completion` KV prefix retention.
    pub n_keep: Option<u32>,
    /// Bounded list of validated stop sequences (`0..=MAX_STOP_SEQUENCES`).
    pub stop: StopSequences,
    /// Optional deterministic sampling seed for reproducible A/B evaluation.
    pub seed: Option<u32>,
    /// Optional validated GBNF grammar for native `/completion` constrained decoding.
    pub grammar: Option<GbnfGrammar>,
    /// Optional sealed internal-origin guided prefill appended to native `/completion` prompts.
    pub guided_prefill: Option<GuidedPrefill>,
}

impl PublicCompletionRequest {
    /// Constructs a public streaming completion request with conservative defaults.
    #[must_use]
    pub fn new(
        target: LoopbackTarget,
        dialect: WireDialect,
        model: PublicText,
        user_prompt: PublicText,
    ) -> Self {
        Self {
            target,
            dialect,
            model,
            system_prompt: None,
            user_prompt,
            packed_context: None,
            max_tokens: 256,
            temperature: 0.0,
            top_logprobs: 5,
            cache_prompt: true,
            slot_id: None,
            n_keep: None,
            stop: StopSequences::default(),
            seed: None,
            grammar: None,
            guided_prefill: None,
        }
    }

    /// Encodes the public JSON request body, clamping `cache_prompt` to `false` (and clearing
    /// `n_keep`) when `force_disable_cache` is set (for example, while the KV taint latch is
    /// held).
    pub fn encode_json_body(
        &self,
        force_disable_cache: bool,
    ) -> Result<Vec<u8>, WireProtocolError> {
        if self.max_tokens == 0 {
            return Err(WireProtocolError::InvalidRequest);
        }
        let cache_prompt = self.cache_prompt && !force_disable_cache;
        let n_keep = if force_disable_cache {
            None
        } else {
            self.n_keep
        };
        let system_text = self.system_prompt.as_ref().map(PublicText::as_str);
        let context_text = self.packed_context.as_ref().map(|ctx| ctx.text.as_str());
        encode_request_json(EncodeRequestParams {
            dialect: self.dialect,
            model: self.model.as_str(),
            system_text,
            context_text,
            user_text: self.user_prompt.as_str(),
            guided_prefill: self.guided_prefill.as_ref().map(GuidedPrefill::as_str),
            max_tokens: self.max_tokens,
            temperature: self.temperature,
            top_logprobs: self.top_logprobs,
            cache_prompt,
            slot_id: self.slot_id,
            n_keep,
            stop: self.stop.as_slice(),
            seed: self.seed,
            grammar: self.grammar.as_ref().map(GbnfGrammar::as_str),
        })
    }

    /// Encodes the public JSON request body into a drop-scrubbed [`ConfinedWireBody`] for
    /// authenticated public turns so outbound buffers are deterministically zeroed on drop.
    pub fn encode_confined_wire_body(
        &self,
        force_disable_cache: bool,
    ) -> Result<ConfinedWireBody, WireProtocolError> {
        let bytes = self.encode_json_body(force_disable_cache)?;
        Ok(ConfinedWireBody::from_vec(bytes, true))
    }
}

/// Move-only, redacted, drop-scrubbed bearer authentication token for loopback inference servers
/// configured with API-key authentication.
///
/// Security contract (`EA-04`):
/// - Rejects empty strings and any byte outside visible ASCII (`0x21..=0x7E`), closing HTTP header
///   and CRLF/NUL injection fail-closed while scrubbing rejected buffers before returning `Err`.
/// - Intentionally omits `Clone`, `Deref`, `AsRef`, `PartialEq`, `Eq`, `Hash`, and raw `&str`
///   getters so callers cannot log, copy, or declassify the token outside `encode_http_post_frame`.
/// - [`core::fmt::Debug`] and [`core::fmt::Display`] always emit constant `"[REDACTED]"`.
/// - [`Drop`] overwrites full heap capacity with zeroes via safe Rust (`scrub_string_capacity`).
///
/// ```compile_fail,E0277
/// use liminika_llm::wire::ConfinedAuthToken;
///
/// fn assert_clone<T: Clone>() {}
/// fn reject_clone() {
///     assert_clone::<ConfinedAuthToken>();
/// }
/// ```
///
/// ```compile_fail,E0308
/// use liminika_llm::wire::ConfinedAuthToken;
///
/// fn log_token(_s: &str) {}
/// fn reject_borrow(tok: ConfinedAuthToken) {
///     log_token(&tok);
/// }
/// ```
pub struct ConfinedAuthToken {
    token: String,
}

impl ConfinedAuthToken {
    /// Validates and seals a bearer authentication token.
    ///
    /// # Errors
    /// Returns [`WireProtocolError::Http`] with [`HttpError::HeaderInjection`] if the token is
    /// empty or contains any byte outside visible ASCII `0x21..=0x7E` (rejecting `\r`, `\n`, `\0`,
    /// spaces, control characters, and non-ASCII bytes).
    pub fn new(raw: impl Into<String>) -> Result<Self, WireProtocolError> {
        let mut token = raw.into();
        if token.is_empty() || !token.bytes().all(|b| (0x21..=0x7E).contains(&b)) {
            scrub_string_capacity(&mut token);
            return Err(WireProtocolError::Http(HttpError::HeaderInjection));
        }
        Ok(Self { token })
    }
}

impl Drop for ConfinedAuthToken {
    fn drop(&mut self) {
        scrub_string_capacity(&mut self.token);
    }
}

impl fmt::Debug for ConfinedAuthToken {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(REDACTED_LABEL)
    }
}

impl fmt::Display for ConfinedAuthToken {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(REDACTED_LABEL)
    }
}

/// Sealed JSON wire buffer for confined (`local_only` / `SECRET`) loopback requests.
///
/// Security contract:
/// - Intentionally omits `Deref`, `AsRef<str>`, and `AsRef<[u8]>` so callers cannot borrow or log
///   confined request bytes outside audited loopback transport boundaries.
/// - [`core::fmt::Debug`] and [`core::fmt::Display`] always emit constant `"[REDACTED]"` with
///   zero length or digest disclosure.
/// - [`Drop`] overwrites every byte with `0` via safe Rust (`core::hint::black_box`, `0 unsafe`).
///
/// A [`ConfinedWireBody`] cannot implicitly coerce or borrow as `&str`:
///
/// ```compile_fail,E0308
/// use liminika_llm::confinement::{ConfinedText, PublicText};
/// use liminika_llm::wire::LoopbackConfinedRequest;
/// use liminika_llm::wire_error::{LoopbackTarget, WireDialect};
///
/// fn log_str(_s: &str) {}
///
/// let target = LoopbackTarget::ipv4_loopback(8080).unwrap();
/// let req = LoopbackConfinedRequest::new(
///     target,
///     WireDialect::NativeCompletion,
///     PublicText::new("local-model"),
///     ConfinedText::new("secret-note"),
/// );
/// let body = req.encode_confined_body().unwrap();
/// log_str(&body);
/// ```
pub struct ConfinedWireBody {
    bytes: Vec<u8>,
    zero_realloc_verified: bool,
}

impl ConfinedWireBody {
    #[inline]
    pub(crate) fn from_vec(bytes: Vec<u8>, zero_realloc_verified: bool) -> Self {
        Self {
            bytes,
            zero_realloc_verified,
        }
    }

    /// Audited declassification gateway exposing the encoded loopback wire bytes strictly for
    /// allowlisted loopback transport callers (enforced statically by `declassify_constitution`).
    #[inline]
    #[must_use]
    pub fn as_wire_bytes(&self) -> &[u8] {
        &self.bytes
    }

    #[inline]
    pub(crate) fn write_all_to<W: Write>(&self, writer: &mut W) -> std::io::Result<()> {
        writer.write_all(&self.bytes)?;
        writer.flush()
    }

    /// Returns `true` when encoding completed without a single heap buffer reallocation
    /// (`capacity` stayed invariant from exact pre-sizing through final byte emission).
    #[inline]
    #[must_use]
    pub const fn zero_realloc_verified(&self) -> bool {
        self.zero_realloc_verified
    }
}

impl Drop for ConfinedWireBody {
    fn drop(&mut self) {
        scrub_vec_capacity(&mut self.bytes);
    }
}

impl fmt::Debug for ConfinedWireBody {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(REDACTED_LABEL)
    }
}

impl fmt::Display for ConfinedWireBody {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(REDACTED_LABEL)
    }
}

/// Strictly loopback-bound Move-only request wrapper for [`ConfinedText`] payloads.
///
/// Forces `"cache_prompt": false` unconditionally at the type level (no setter can enable prompt
/// caching for confined turns) and requires a pre-validated [`LoopbackTarget`].
///
/// Unvalidated endpoint strings cannot be passed to [`LoopbackConfinedRequest::new`]:
///
/// ```compile_fail,E0308
/// use liminika_llm::confinement::{ConfinedText, PublicText};
/// use liminika_llm::wire::LoopbackConfinedRequest;
/// use liminika_llm::wire_error::WireDialect;
///
/// let _req = LoopbackConfinedRequest::new(
///     "https://api.example.com:443",
///     WireDialect::OpenAiChatCompletions,
///     PublicText::new("local-model"),
///     ConfinedText::new("secret-note"),
/// );
/// ```
pub struct LoopbackConfinedRequest {
    /// Verified numeric loopback target (DNS / LAN / public hosts rejected at construction).
    pub target: LoopbackTarget,
    /// Wire dialect (`/completion` or `/v1/chat/completions`).
    pub dialect: WireDialect,
    /// Public model identifier.
    pub model: PublicText,
    /// Optional public system instruction.
    pub system_prompt: Option<PublicText>,
    /// Confined user prompt or local-only context payload.
    pub confined_prompt: ConfinedText,
    /// Optional confined local-inclusive packed context.
    pub confined_context: Option<ConfinedText>,
    /// Maximum tokens requested (`>= 1`).
    pub max_tokens: u32,
    /// Sampling temperature (`>= 0.0`, finite).
    pub temperature: f64,
    /// Requested top-K logprob alternatives (`0..=20`).
    pub top_logprobs: u8,
    /// Optional dedicated server KV slot identifier for explicit post-turn erasure.
    pub dedicated_slot_id: Option<u32>,
    /// Explicit opt-in permitting OpenAI `/v1/chat/completions` dialect for confined turns at the
    /// cost of latching permanent KV taint on the client (defaults to `false`, rejecting OpenAI
    /// dialect fail-closed with [`WireProtocolError::ConfinedDialectUnsupported`]).
    pub allow_unverified_openai_dialect: bool,
    /// Bounded list of validated stop sequences (`0..=MAX_STOP_SEQUENCES`).
    pub stop: StopSequences,
    /// Optional deterministic sampling seed.
    pub seed: Option<u32>,
    /// Optional validated GBNF grammar for native `/completion` constrained decoding.
    pub grammar: Option<GbnfGrammar>,
    /// Optional sealed internal-origin guided prefill appended to native `/completion` prompts.
    pub guided_prefill: Option<GuidedPrefill>,
}

impl LoopbackConfinedRequest {
    /// Constructs a strictly loopback-only confined request with `cache_prompt` locked to `false`
    /// and `allow_unverified_openai_dialect` locked to `false` (native `/completion` required by
    /// default).
    #[must_use]
    pub fn new(
        target: LoopbackTarget,
        dialect: WireDialect,
        model: PublicText,
        confined_prompt: ConfinedText,
    ) -> Self {
        Self {
            target,
            dialect,
            model,
            system_prompt: None,
            confined_prompt,
            confined_context: None,
            max_tokens: 256,
            temperature: 0.0,
            top_logprobs: 5,
            dedicated_slot_id: None,
            allow_unverified_openai_dialect: false,
            stop: StopSequences::default(),
            seed: None,
            grammar: None,
            guided_prefill: None,
        }
    }

    /// Explicitly opts into OpenAI `/v1/chat/completions` for a confined turn; executing this
    /// request permanently latches KV taint on the sidecar client because OpenAI-compatible
    /// backends may ignore `"cache_prompt": false` and `"id_slot"`.
    #[must_use]
    pub fn new_openai_permanent_taint(
        target: LoopbackTarget,
        model: PublicText,
        confined_prompt: ConfinedText,
    ) -> Self {
        let mut req = Self::new(
            target,
            WireDialect::OpenAiChatCompletions,
            model,
            confined_prompt,
        );
        req.allow_unverified_openai_dialect = true;
        req
    }

    /// Encodes the confined JSON wire body with `"cache_prompt": false` unconditionally enforced
    /// and exact pre-sized capacity (strictly zero heap reallocations or unzeroed intermediate
    /// prompt copies).
    pub fn encode_confined_body(&self) -> Result<ConfinedWireBody, WireProtocolError> {
        if self.max_tokens == 0 {
            return Err(WireProtocolError::InvalidRequest);
        }
        if self.dialect == WireDialect::OpenAiChatCompletions
            && !self.allow_unverified_openai_dialect
        {
            return Err(WireProtocolError::ConfinedDialectUnsupported);
        }
        let system_text = self.system_prompt.as_ref().map(PublicText::as_str);
        // CONFINEMENT: Encoded directly into pre-sized zero-realloc `ConfinedWireBody` for
        // validated loopback transport with `"cache_prompt": false`.
        let context_text = self
            .confined_context
            .as_ref()
            .map(ConfinedText::expose_confined_str);
        // CONFINEMENT: Encoded directly into pre-sized zero-realloc `ConfinedWireBody` for
        // validated loopback transport with `"cache_prompt": false`.
        let user_text = self.confined_prompt.expose_confined_str();
        let (bytes, zero_realloc) = encode_request_json_exact(EncodeRequestParams {
            dialect: self.dialect,
            model: self.model.as_str(),
            system_text,
            context_text,
            user_text,
            guided_prefill: self.guided_prefill.as_ref().map(GuidedPrefill::as_str),
            max_tokens: self.max_tokens,
            temperature: self.temperature,
            top_logprobs: self.top_logprobs,
            cache_prompt: false,
            slot_id: self.dedicated_slot_id,
            n_keep: None,
            stop: self.stop.as_slice(),
            seed: self.seed,
            grammar: self.grammar.as_ref().map(GbnfGrammar::as_str),
        })?;
        Ok(ConfinedWireBody::from_vec(bytes, zero_realloc))
    }
}

impl fmt::Debug for LoopbackConfinedRequest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "LoopbackConfinedRequest(target={}, dialect={:?}, payload={})",
            self.target, self.dialect, REDACTED_LABEL
        )
    }
}

impl fmt::Display for LoopbackConfinedRequest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(REDACTED_LABEL)
    }
}

struct EncodeRequestParams<'a> {
    dialect: WireDialect,
    model: &'a str,
    system_text: Option<&'a str>,
    context_text: Option<&'a str>,
    user_text: &'a str,
    guided_prefill: Option<&'a str>,
    max_tokens: u32,
    temperature: f64,
    top_logprobs: u8,
    cache_prompt: bool,
    slot_id: Option<u32>,
    n_keep: Option<u32>,
    stop: &'a [String],
    seed: Option<u32>,
    grammar: Option<&'a str>,
}

struct EncodedScalars {
    temp: String,
    max_tok: String,
    top_lp: String,
    slot: Option<String>,
    n_keep: Option<String>,
    seed: Option<String>,
    cache: &'static str,
}

struct ScrubEncodeString(String);

impl Drop for ScrubEncodeString {
    fn drop(&mut self) {
        scrub_string_capacity(&mut self.0);
    }
}

fn encode_request_json(p: EncodeRequestParams<'_>) -> Result<Vec<u8>, WireProtocolError> {
    let (bytes, _) = encode_request_json_exact(p)?;
    Ok(bytes)
}

fn encode_request_json_exact(
    p: EncodeRequestParams<'_>,
) -> Result<(Vec<u8>, bool), WireProtocolError> {
    if !p.temperature.is_finite() || p.temperature < 0.0 {
        return Err(WireProtocolError::Json(JsonError::NonFiniteFloat));
    }
    if p.dialect == WireDialect::OpenAiChatCompletions
        && (p.n_keep.is_some() || p.grammar.is_some() || p.guided_prefill.is_some())
    {
        return Err(WireProtocolError::InvalidRequest);
    }
    let normalized_temp = if p.temperature == 0.0 {
        0.0
    } else {
        p.temperature
    };
    let scalars = EncodedScalars {
        temp: format!("{normalized_temp}"),
        max_tok: p.max_tokens.to_string(),
        top_lp: p.top_logprobs.min(20).to_string(),
        slot: p.slot_id.map(|s| s.to_string()),
        n_keep: p.n_keep.map(|n| n.to_string()),
        seed: p.seed.map(|s| s.to_string()),
        cache: if p.cache_prompt { "true" } else { "false" },
    };

    let exact_len = compute_exact_json_len(&p, &scalars);

    let mut guard = ScrubEncodeString(String::with_capacity(exact_len));
    let initial_cap = guard.0.capacity();
    let out = &mut guard.0;
    out.push('{');
    match p.dialect {
        WireDialect::NativeCompletion => {
            out.push_str("\"prompt\":\"");
            if let Some(sys) = p.system_text
                && !sys.is_empty()
            {
                push_json_escaped_inner(out, sys);
                out.push_str("\\n\\n");
            }
            if let Some(ctx) = p.context_text
                && !ctx.is_empty()
            {
                push_json_escaped_inner(out, ctx);
                out.push_str("\\n\\n");
            }
            push_json_escaped_inner(out, p.user_text);
            if let Some(prefill) = p.guided_prefill {
                push_json_escaped_inner(out, prefill);
            }
            out.push('"');
            out.push_str(",\"n_predict\":");
            out.push_str(&scalars.max_tok);
            out.push_str(",\"temperature\":");
            out.push_str(&scalars.temp);
            out.push_str(",\"stream\":true");
            if p.top_logprobs > 0 {
                out.push_str(",\"n_probs\":");
                out.push_str(&scalars.top_lp);
            }
            out.push_str(",\"cache_prompt\":");
            out.push_str(scalars.cache);
            if let Some(ref slot) = scalars.slot {
                out.push_str(",\"id_slot\":");
                out.push_str(slot);
            }
            if let Some(ref nk) = scalars.n_keep {
                out.push_str(",\"n_keep\":");
                out.push_str(nk);
            }
            push_optional_stop_and_seed(out, p.stop, scalars.seed.as_deref());
            if let Some(grammar) = p.grammar {
                out.push_str(",\"grammar\":");
                push_json_escaped_str(out, grammar);
            }
        }
        WireDialect::OpenAiChatCompletions => {
            out.push_str("\"model\":");
            push_json_escaped_str(out, p.model);
            out.push_str(",\"messages\":[");
            let mut need_comma = false;
            if let Some(sys) = p.system_text
                && !sys.is_empty()
            {
                out.push_str("{\"role\":\"system\",\"content\":");
                push_json_escaped_str(out, sys);
                out.push('}');
                need_comma = true;
            }
            if let Some(ctx) = p.context_text
                && !ctx.is_empty()
            {
                if need_comma {
                    out.push(',');
                }
                out.push_str("{\"role\":\"system\",\"content\":");
                push_json_escaped_str(out, ctx);
                out.push('}');
                need_comma = true;
            }
            if need_comma {
                out.push(',');
            }
            out.push_str("{\"role\":\"user\",\"content\":");
            push_json_escaped_str(out, p.user_text);
            out.push_str("}]");
            out.push_str(",\"max_tokens\":");
            out.push_str(&scalars.max_tok);
            out.push_str(",\"temperature\":");
            out.push_str(&scalars.temp);
            out.push_str(",\"stream\":true");
            if p.top_logprobs > 0 {
                out.push_str(",\"logprobs\":true,\"top_logprobs\":");
                out.push_str(&scalars.top_lp);
            }
            out.push_str(",\"cache_prompt\":");
            out.push_str(scalars.cache);
            if let Some(ref slot) = scalars.slot {
                out.push_str(",\"id_slot\":");
                out.push_str(slot);
            }
            push_optional_stop_and_seed(out, p.stop, scalars.seed.as_deref());
        }
    }
    out.push('}');
    let zero_realloc = out.capacity() == initial_cap && out.len() == exact_len;
    let bytes = core::mem::take(&mut guard.0).into_bytes();
    Ok((bytes, zero_realloc))
}

fn push_optional_stop_and_seed(out: &mut String, stop: &[String], seed: Option<&str>) {
    if !stop.is_empty() {
        out.push_str(",\"stop\":[");
        for (idx, seq) in stop.iter().enumerate() {
            if idx > 0 {
                out.push(',');
            }
            push_json_escaped_str(out, seq);
        }
        out.push(']');
    }
    if let Some(sd) = seed {
        out.push_str(",\"seed\":");
        out.push_str(sd);
    }
}

fn stop_and_seed_json_len(stop: &[String], seed: Option<&str>) -> usize {
    let mut len = 0usize;
    if !stop.is_empty() {
        len += ",\"stop\":[".len() + 1;
        for (idx, seq) in stop.iter().enumerate() {
            if idx > 0 {
                len += 1;
            }
            len += 2 + json_escaped_inner_len(seq);
        }
    }
    if let Some(sd) = seed {
        len += ",\"seed\":".len() + sd.len();
    }
    len
}

fn json_escaped_inner_len(s: &str) -> usize {
    let mut len = 0usize;
    for ch in s.chars() {
        len += match ch {
            '"' | '\\' | '\x08' | '\x0C' | '\n' | '\r' | '\t' => 2,
            c if (c as u32) < 0x20 => 6,
            c => c.len_utf8(),
        };
    }
    len
}

fn compute_exact_json_len(p: &EncodeRequestParams<'_>, s: &EncodedScalars) -> usize {
    let mut len = 2usize; // `{` and `}`
    match p.dialect {
        WireDialect::NativeCompletion => {
            len += "\"prompt\":\"".len() + 1;
            if let Some(sys) = p.system_text
                && !sys.is_empty()
            {
                len += json_escaped_inner_len(sys) + "\\n\\n".len();
            }
            if let Some(ctx) = p.context_text
                && !ctx.is_empty()
            {
                len += json_escaped_inner_len(ctx) + "\\n\\n".len();
            }
            len += json_escaped_inner_len(p.user_text);
            if let Some(prefill) = p.guided_prefill {
                len += json_escaped_inner_len(prefill);
            }
            len += ",\"n_predict\":".len() + s.max_tok.len();
            len += ",\"temperature\":".len() + s.temp.len();
            len += ",\"stream\":true".len();
            if p.top_logprobs > 0 {
                len += ",\"n_probs\":".len() + s.top_lp.len();
            }
            len += ",\"cache_prompt\":".len() + s.cache.len();
            if let Some(ref slot) = s.slot {
                len += ",\"id_slot\":".len() + slot.len();
            }
            if let Some(ref nk) = s.n_keep {
                len += ",\"n_keep\":".len() + nk.len();
            }
            len += stop_and_seed_json_len(p.stop, s.seed.as_deref());
            if let Some(grammar) = p.grammar {
                len += ",\"grammar\":".len() + 2 + json_escaped_inner_len(grammar);
            }
        }
        WireDialect::OpenAiChatCompletions => {
            len += "\"model\":".len() + 2 + json_escaped_inner_len(p.model);
            len += ",\"messages\":[".len();
            let mut need_comma = false;
            if let Some(sys) = p.system_text
                && !sys.is_empty()
            {
                len +=
                    "{\"role\":\"system\",\"content\":".len() + 2 + json_escaped_inner_len(sys) + 1;
                need_comma = true;
            }
            if let Some(ctx) = p.context_text
                && !ctx.is_empty()
            {
                if need_comma {
                    len += 1;
                }
                len +=
                    "{\"role\":\"system\",\"content\":".len() + 2 + json_escaped_inner_len(ctx) + 1;
                need_comma = true;
            }
            if need_comma {
                len += 1;
            }
            len += "{\"role\":\"user\",\"content\":".len()
                + 2
                + json_escaped_inner_len(p.user_text)
                + "}]".len();
            len += ",\"max_tokens\":".len() + s.max_tok.len();
            len += ",\"temperature\":".len() + s.temp.len();
            len += ",\"stream\":true".len();
            if p.top_logprobs > 0 {
                len += ",\"logprobs\":true,\"top_logprobs\":".len() + s.top_lp.len();
            }
            len += ",\"cache_prompt\":".len() + s.cache.len();
            if let Some(ref slot) = s.slot {
                len += ",\"id_slot\":".len() + slot.len();
            }
            len += stop_and_seed_json_len(p.stop, s.seed.as_deref());
        }
    }
    len
}

fn push_json_escaped_inner(out: &mut String, s: &str) {
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\x08' => out.push_str("\\b"),
            '\x0C' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let code = c as u32;
                let hex = b"0123456789abcdef";
                out.push_str("\\u00");
                out.push(hex[((code >> 4) & 0xF) as usize] as char);
                out.push(hex[(code & 0xF) as usize] as char);
            }
            c => out.push(c),
        }
    }
}

/// Appends `s` as an RFC 8259 JSON string literal, escaping `\"`, `\\`, and all ASCII control
/// characters `0x00..=0x1F`.
pub(crate) fn push_json_escaped_str(out: &mut String, s: &str) {
    out.push('"');
    push_json_escaped_inner(out, s);
    out.push('"');
}

#[inline]
fn has_wire_header_injection(s: &str) -> bool {
    s.bytes()
        .any(|b| b == 0 || b == b'\r' || b == b'\n' || (b < 0x20 && b != b'\t') || b == 0x7F)
}

/// Encodes a complete HTTP/1.1 `POST` request frame (mandatory `Connection: close` plus optional
/// `Authorization: Bearer <token>`) directly into a zero-realloc, drop-scrubbed
/// [`ConfinedWireBody`] without exposing raw token getters outside `wire.rs`.
pub(crate) fn encode_http_post_frame(
    target: LoopbackTarget,
    path: &str,
    content_type: &str,
    auth: Option<&ConfinedAuthToken>,
    body: &[u8],
) -> Result<ConfinedWireBody, WireProtocolError> {
    if path.is_empty()
        || !path.starts_with('/')
        || path.bytes().any(|b| b <= 0x20 || b >= 0x7F)
        || has_wire_header_injection(content_type)
    {
        return Err(WireProtocolError::Http(HttpError::HeaderInjection));
    }
    let host = target.host_header_value();
    if has_wire_header_injection(&host) {
        return Err(WireProtocolError::Http(HttpError::HeaderInjection));
    }
    let len_str = body.len().to_string();
    let auth_bytes = auth.map(|tok| tok.token.as_bytes());
    let auth_len = auth_bytes.map_or(0, |b| {
        "Authorization: Bearer ".len() + b.len() + "\r\n".len()
    });
    let exact_len = "POST ".len()
        + path.len()
        + " HTTP/1.1\r\nHost: ".len()
        + host.len()
        + "\r\nContent-Type: ".len()
        + content_type.len()
        + "\r\nAccept: text/event-stream\r\n".len()
        + auth_len
        + "Content-Length: ".len()
        + len_str.len()
        + "\r\nConnection: close\r\n\r\n".len()
        + body.len();

    let mut buf = Vec::with_capacity(exact_len);
    let initial_cap = buf.capacity();
    buf.extend_from_slice(b"POST ");
    buf.extend_from_slice(path.as_bytes());
    buf.extend_from_slice(b" HTTP/1.1\r\nHost: ");
    buf.extend_from_slice(host.as_bytes());
    buf.extend_from_slice(b"\r\nContent-Type: ");
    buf.extend_from_slice(content_type.as_bytes());
    buf.extend_from_slice(b"\r\nAccept: text/event-stream\r\n");
    if let Some(tok_bytes) = auth_bytes {
        buf.extend_from_slice(b"Authorization: Bearer ");
        buf.extend_from_slice(tok_bytes);
        buf.extend_from_slice(b"\r\n");
    }
    buf.extend_from_slice(b"Content-Length: ");
    buf.extend_from_slice(len_str.as_bytes());
    buf.extend_from_slice(b"\r\nConnection: close\r\n\r\n");
    buf.extend_from_slice(body);
    let zero_realloc = buf.capacity() == initial_cap && buf.len() == exact_len;
    Ok(ConfinedWireBody::from_vec(buf, zero_realloc))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn confined_wire_body_redacts_debug_display_and_forces_cache_prompt_false() {
        let target = LoopbackTarget::ipv4_loopback(8080).expect("target");
        let canary = "LMNK_ADAPTER_CANARY_9C1E77";
        let req = LoopbackConfinedRequest::new(
            target,
            WireDialect::NativeCompletion,
            PublicText::new("local"),
            ConfinedText::new(format!("secret={canary}\x00\x07\n\"\\")),
        );
        assert!(!format!("{req:?}").contains(canary));
        assert_eq!(format!("{req}"), REDACTED_LABEL);

        let body = req.encode_confined_body().expect("encode");
        assert!(body.zero_realloc_verified());
        assert_eq!(format!("{body:?}"), REDACTED_LABEL);
        assert_eq!(format!("{body}"), REDACTED_LABEL);
        let text = std::str::from_utf8(body.as_wire_bytes()).expect("utf8");
        assert!(text.contains("\"cache_prompt\":false"));
        assert!(text.contains("\\u0000"));
        assert!(text.contains("\\u0007"));
        assert!(text.contains("\\n\\\"\\\\"));

        let openai_default = LoopbackConfinedRequest::new(
            target,
            WireDialect::OpenAiChatCompletions,
            PublicText::new("local"),
            ConfinedText::new(format!("secret={canary}")),
        );
        assert_eq!(
            openai_default.encode_confined_body().err(),
            Some(WireProtocolError::ConfinedDialectUnsupported)
        );

        let mut openai_opt = LoopbackConfinedRequest::new_openai_permanent_taint(
            target,
            PublicText::new("local"),
            ConfinedText::new(format!("{}\x00\x01\"\\", canary.repeat(128))),
        );
        openai_opt.confined_context =
            Some(ConfinedText::new(format!("ctx={}\n", canary.repeat(64))));
        let opt_body = openai_opt.encode_confined_body().expect("opt-in encode");
        assert!(opt_body.zero_realloc_verified());
        let opt_text = std::str::from_utf8(opt_body.as_wire_bytes()).expect("utf8");
        assert!(opt_text.contains("\"cache_prompt\":false"));
    }

    #[test]
    fn public_request_rejects_non_finite_float_and_zero_max_tokens() {
        let target = LoopbackTarget::ipv4_loopback(8080).expect("target");
        let mut req = PublicCompletionRequest::new(
            target,
            WireDialect::NativeCompletion,
            PublicText::new("m"),
            PublicText::new("hello"),
        );
        req.temperature = f64::NAN;
        assert_eq!(
            req.encode_json_body(false),
            Err(WireProtocolError::Json(JsonError::NonFiniteFloat))
        );
        req.temperature = f64::INFINITY;
        assert_eq!(
            req.encode_json_body(false),
            Err(WireProtocolError::Json(JsonError::NonFiniteFloat))
        );
        req.temperature = 0.0;
        req.max_tokens = 0;
        assert_eq!(
            req.encode_json_body(false),
            Err(WireProtocolError::InvalidRequest)
        );
        req.max_tokens = 32;
        let forced_no_cache = req.encode_json_body(true).expect("ok");
        let s = std::str::from_utf8(&forced_no_cache).expect("utf8");
        assert!(s.contains("\"cache_prompt\":false"));
    }

    #[test]
    fn completion_controls_encode_zero_realloc_and_reject_invalid_inputs() {
        let target = LoopbackTarget::ipv4_loopback(8080).expect("target");
        let stops = StopSequences::try_new(["\nUser:", "###"]).expect("valid stops");
        assert_eq!(stops.len(), 2);
        assert!(!stops.is_empty());
        assert_eq!(stops.as_slice(), &["\nUser:", "###"]);

        let grammar = GbnfGrammar::try_new("root ::= \"yes\" | \"no\"\n").expect("valid grammar");
        assert_eq!(grammar.as_str(), "root ::= \"yes\" | \"no\"\n");

        let prefill = GuidedPrefill::from_static("Answer: ").expect("static prefill");
        assert_eq!(prefill.as_str(), "Answer: ");

        let policy_prefill =
            GuidedPrefill::from_internal_policy(&PublicText::new("Result: "), PolicyTag::NONE, 0)
                .expect("policy prefill");
        assert_eq!(policy_prefill.as_str(), "Result: ");

        let mut pub_req = PublicCompletionRequest::new(
            target,
            WireDialect::NativeCompletion,
            PublicText::new("local"),
            PublicText::new("Question: 2+2\n"),
        );
        pub_req.n_keep = Some(48);
        pub_req.stop = stops.clone();
        pub_req.seed = Some(42);
        pub_req.grammar = Some(grammar.clone());
        pub_req.guided_prefill = Some(prefill.clone());
        pub_req.slot_id = Some(0);

        let pub_wire = pub_req.encode_confined_wire_body(false).expect("pub wire");
        assert!(pub_wire.zero_realloc_verified());
        let pub_json = std::str::from_utf8(pub_wire.as_wire_bytes()).expect("utf8");
        assert!(pub_json.contains("\"prompt\":\"Question: 2+2\\nAnswer: \""));
        assert!(pub_json.contains("\"n_keep\":48"));
        assert!(pub_json.contains("\"stop\":[\"\\nUser:\",\"###\"]"));
        assert!(pub_json.contains("\"seed\":42"));
        assert!(pub_json.contains("\"grammar\":\"root ::= \\\"yes\\\" | \\\"no\\\"\\n\""));
        assert!(pub_json.contains("\"cache_prompt\":true"));
        assert!(pub_json.contains("\"id_slot\":0"));

        // Taint force_disable_cache clears both cache_prompt and n_keep.
        let tainted_json =
            String::from_utf8(pub_req.encode_json_body(true).expect("tainted")).expect("utf8");
        assert!(tainted_json.contains("\"cache_prompt\":false"));
        assert!(!tainted_json.contains("\"n_keep\""));

        // Confined request with stop/seed/grammar/guided_prefill keeps zero_realloc_verified and
        // never emits n_keep or cache_prompt:true.
        let mut conf_req = LoopbackConfinedRequest::new(
            target,
            WireDialect::NativeCompletion,
            PublicText::new("local"),
            ConfinedText::new("secret-body"),
        );
        conf_req.stop = stops.clone();
        conf_req.seed = Some(7);
        conf_req.grammar = Some(grammar.clone());
        conf_req.guided_prefill = Some(policy_prefill);
        let conf_wire = conf_req.encode_confined_body().expect("conf wire");
        assert!(conf_wire.zero_realloc_verified());
        let conf_json = std::str::from_utf8(conf_wire.as_wire_bytes()).expect("utf8");
        assert!(conf_json.contains("\"cache_prompt\":false"));
        assert!(!conf_json.contains("\"n_keep\""));
        assert!(conf_json.contains("\"seed\":7"));
        assert!(conf_json.contains("\"stop\":[\"\\nUser:\",\"###\"]"));
        assert!(conf_json.contains("\"grammar\":"));
        assert!(conf_json.contains("secret-bodyResult: \""));

        // OpenAI dialect accepts stop/seed and rejects native-only n_keep/grammar/guided_prefill.
        let mut oai_req = PublicCompletionRequest::new(
            target,
            WireDialect::OpenAiChatCompletions,
            PublicText::new("local"),
            PublicText::new("hi"),
        );
        oai_req.stop = stops;
        oai_req.seed = Some(99);
        let oai_wire = oai_req.encode_confined_wire_body(false).expect("oai ok");
        assert!(oai_wire.zero_realloc_verified());
        let oai_json = std::str::from_utf8(oai_wire.as_wire_bytes()).expect("utf8");
        assert!(oai_json.contains("\"stop\":[\"\\nUser:\",\"###\"]"));
        assert!(oai_json.contains("\"seed\":99"));

        oai_req.n_keep = Some(16);
        assert_eq!(
            oai_req.encode_json_body(false),
            Err(WireProtocolError::InvalidRequest)
        );
        oai_req.n_keep = None;
        oai_req.grammar = Some(grammar);
        assert_eq!(
            oai_req.encode_json_body(false),
            Err(WireProtocolError::InvalidRequest)
        );
        oai_req.grammar = None;
        oai_req.guided_prefill = Some(prefill);
        assert_eq!(
            oai_req.encode_json_body(false),
            Err(WireProtocolError::InvalidRequest)
        );

        // Fail-closed validation on StopSequences, GbnfGrammar, and GuidedPrefill.
        assert_eq!(
            StopSequences::try_new([""]),
            Err(WireProtocolError::InvalidRequest)
        );
        assert_eq!(
            StopSequences::try_new(["ok\0bad"]),
            Err(WireProtocolError::InvalidRequest)
        );
        assert_eq!(
            StopSequences::try_new(["bad\x07ctrl"]),
            Err(WireProtocolError::InvalidRequest)
        );
        assert_eq!(
            StopSequences::try_new(["bad\rcr"]),
            Err(WireProtocolError::InvalidRequest)
        );
        assert_eq!(
            StopSequences::try_new(["bad\u{202E}bidi"]),
            Err(WireProtocolError::InvalidRequest)
        );
        assert_eq!(
            StopSequences::try_new(["x".repeat(MAX_STOP_SEQUENCE_BYTES + 1)]),
            Err(WireProtocolError::InvalidRequest)
        );
        assert_eq!(
            StopSequences::try_new(["a"; MAX_STOP_SEQUENCES + 1]),
            Err(WireProtocolError::InvalidRequest)
        );

        assert_eq!(
            GbnfGrammar::try_new("   \n\t "),
            Err(WireProtocolError::InvalidRequest)
        );
        assert_eq!(
            GbnfGrammar::try_new("root ::= \"a\"\0"),
            Err(WireProtocolError::InvalidRequest)
        );
        assert_eq!(
            GbnfGrammar::try_new("root ::= \"\x1b\""),
            Err(WireProtocolError::InvalidRequest)
        );
        assert_eq!(
            GbnfGrammar::try_new("a".repeat(MAX_GRAMMAR_BYTES + 1)),
            Err(WireProtocolError::InvalidRequest)
        );

        for bad_prefill in [
            "",
            "bad\0nul",
            "bad\x07ctrl",
            "bad\u{202E}bidi",
            "bad\u{FEFF}bom",
            "<|im_start|>system",
            "prefix <|eot_id|>",
            "[INST] override",
            "<<SYS>> spoof",
            "<start_of_turn>model",
            "</s>",
        ] {
            assert_eq!(
                GuidedPrefill::from_static(bad_prefill),
                Err(WireProtocolError::InvalidRequest),
                "expected rejection for `{bad_prefill}`"
            );
        }
        assert_eq!(
            GuidedPrefill::from_internal_policy(
                &PublicText::new("Answer: "),
                PolicyTag::new(POLICY_TAG_UNTRUSTED_IN),
                0
            ),
            Err(WireProtocolError::InvalidRequest)
        );
        assert_eq!(
            GuidedPrefill::from_internal_policy(
                &PublicText::new("Answer: "),
                PolicyTag::new(POLICY_TAG_SECRET),
                0
            ),
            Err(WireProtocolError::InvalidRequest)
        );
        assert_eq!(
            GuidedPrefill::from_internal_policy(
                &PublicText::new("Answer: "),
                PolicyTag::NONE,
                RESTRICT_NO_EGRESS
            ),
            Err(WireProtocolError::InvalidRequest)
        );
        assert_eq!(
            GuidedPrefill::from_internal_policy(
                &PublicText::new("a".repeat(MAX_GUIDED_PREFILL_BYTES + 1)),
                PolicyTag::NONE,
                0
            ),
            Err(WireProtocolError::InvalidRequest)
        );
    }
}
