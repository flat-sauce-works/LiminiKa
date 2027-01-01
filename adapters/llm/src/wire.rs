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

use crate::confinement::{
    ConfinedText, PublicText, REDACTED_LABEL, scrub_string_capacity, scrub_vec_capacity,
};
use crate::packer::PublicPackedContext;
use crate::wire_controls::validate_user_prefill_stitching;
use crate::wire_error::{HttpError, JsonError, LoopbackTarget, WireDialect, WireProtocolError};

pub use crate::wire_controls::{
    GbnfGrammar, GuidedPrefill, MAX_GRAMMAR_BYTES, MAX_GUIDED_PREFILL_BYTES,
    MAX_STOP_SEQUENCE_BYTES, MAX_STOP_SEQUENCES, StopSequences, validate_appended_partial_prefix,
};

/// Hard upper bound for integer milli-unit sampling temperature (`2_000` = `2.000`).
pub const MAX_TEMPERATURE_MILLI: u32 = 2_000;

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
    /// Requested top-K logprob alternatives per token (`0..=20`, opt-in default `0`).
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
    /// Optional validated GBNF grammar for `/completion` or `/v1/chat/completions` constrained
    /// decoding.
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
            top_logprobs: 0,
            cache_prompt: true,
            slot_id: None,
            n_keep: None,
            stop: StopSequences::default(),
            seed: None,
            grammar: None,
            guided_prefill: None,
        }
    }

    /// Sets sampling temperature from a bounded integer in thousandths
    /// (`0..=MAX_TEMPERATURE_MILLI`, e.g., `0` -> `0.0`, `200` -> `0.2`, `700` -> `0.7`) so
    /// `zero_float` callers can configure temperature without floating-point literals.
    ///
    /// # Errors
    /// Returns [`WireProtocolError::InvalidRequest`] when `milli > MAX_TEMPERATURE_MILLI`.
    #[inline]
    pub fn set_temperature_milli(&mut self, milli: u32) -> Result<(), WireProtocolError> {
        if milli > MAX_TEMPERATURE_MILLI {
            return Err(WireProtocolError::InvalidRequest);
        }
        self.temperature = f64::from(milli) / 1_000.0;
        Ok(())
    }

    /// Builder variant of [`Self::set_temperature_milli`].
    ///
    /// # Errors
    /// Returns [`WireProtocolError::InvalidRequest`] when `milli > MAX_TEMPERATURE_MILLI`.
    #[inline]
    pub fn with_temperature_milli(mut self, milli: u32) -> Result<Self, WireProtocolError> {
        self.set_temperature_milli(milli)?;
        Ok(self)
    }

    fn encode_json_exact(
        &self,
        force_disable_cache: bool,
    ) -> Result<(Vec<u8>, bool), WireProtocolError> {
        if self.max_tokens == 0 {
            return Err(WireProtocolError::InvalidRequest);
        }
        // Reject unsupported extension controls strictly BEFORE `force_disable_cache` masks
        // `n_keep`, and fail closed when cache suppression is required on a dialect whose
        // `cache_suppression` capability is `Lacuna::Unobserved`.
        match self.dialect {
            WireDialect::NativeCompletion => {}
            WireDialect::OpenAiChatCompletions => {
                if self.n_keep.is_some() || self.guided_prefill.is_some() {
                    return Err(WireProtocolError::InvalidRequest);
                }
            }
            WireDialect::OpenAiChatCompletionsStandard => {
                if self.n_keep.is_some()
                    || self.guided_prefill.is_some()
                    || self.grammar.is_some()
                    || self.slot_id.is_some()
                {
                    return Err(WireProtocolError::InvalidRequest);
                }
                if force_disable_cache {
                    return Err(WireProtocolError::ConfinedDialectUnsupported);
                }
            }
        }
        let cache_prompt = self.cache_prompt && !force_disable_cache;
        let n_keep = if force_disable_cache {
            None
        } else {
            self.n_keep
        };
        let system_text = self.system_prompt.as_ref().map(PublicText::as_str);
        let context_text = self.packed_context.as_ref().map(|ctx| ctx.text.as_str());
        encode_request_json_exact(EncodeRequestParams {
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

    /// Encodes the public JSON request body, clamping `cache_prompt` to `false` (and clearing
    /// `n_keep`) when `force_disable_cache` is set (for example, while the KV taint latch is
    /// held).
    pub fn encode_json_body(
        &self,
        force_disable_cache: bool,
    ) -> Result<Vec<u8>, WireProtocolError> {
        let (bytes, _) = self.encode_json_exact(force_disable_cache)?;
        Ok(bytes)
    }

    /// Encodes the public JSON request body into a drop-scrubbed [`ConfinedWireBody`] for
    /// authenticated public turns so outbound buffers are deterministically zeroed on drop and
    /// report the live measured `zero_realloc_verified` status.
    pub fn encode_confined_wire_body(
        &self,
        force_disable_cache: bool,
    ) -> Result<ConfinedWireBody, WireProtocolError> {
        let (bytes, zero_realloc) = self.encode_json_exact(force_disable_cache)?;
        Ok(ConfinedWireBody::from_vec(bytes, zero_realloc))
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
/// - [`Drop`] overwrites the fixed stack token array and length with zeroes via safe Rust
///   ([`liminika_liminal::scrub_bytes_in_place`] + [`liminika_liminal::scrub_slot_in_place`]).
///
/// ```compile_fail,E0277
/// use liminika_llm::wire::ConfinedOutboundBearerToken;
///
/// fn assert_clone<T: Clone>() {}
/// fn reject_clone() {
///     assert_clone::<ConfinedOutboundBearerToken>();
/// }
/// ```
///
/// ```compile_fail,E0308
/// use liminika_llm::wire::ConfinedOutboundBearerToken;
///
/// fn log_token(_s: &str) {}
/// fn reject_borrow(tok: ConfinedOutboundBearerToken) {
///     log_token(&tok);
/// }
/// ```
/// Maximum permitted byte length of a [`ConfinedOutboundBearerToken`] (`256 B`, matching gateway
/// parity).
pub const MAX_OUTBOUND_BEARER_TOKEN_BYTES: usize = 256;

/// Fixed-stack sealed outbound sidecar bearer authentication token (`<= 256 B`, `0` heap copy,
/// `EA-04` scrubbed).
pub struct ConfinedOutboundBearerToken {
    bytes: [u8; MAX_OUTBOUND_BEARER_TOKEN_BYTES],
    len: usize,
}

impl ConfinedOutboundBearerToken {
    /// Validates and seals an outbound bearer authentication token
    /// (`1..=MAX_OUTBOUND_BEARER_TOKEN_BYTES` visible ASCII bytes `0x21..=0x7E`), scrubbing any
    /// caller-owned `String` buffer unconditionally.
    ///
    /// # Errors
    /// Returns [`WireProtocolError::Http`] with [`HttpError::HeaderInjection`] if the token is
    /// empty, exceeds [`MAX_OUTBOUND_BEARER_TOKEN_BYTES`], or contains any byte outside
    /// `0x21..=0x7E`.
    pub fn new(raw: impl Into<String>) -> Result<Self, WireProtocolError> {
        let mut token = raw.into();
        let res = Self::from_str_checked(&token);
        scrub_string_capacity(&mut token);
        res
    }

    /// Validates and seals an outbound bearer token directly from a `&str` without allocating a
    /// temporary heap `String` copy.
    ///
    /// # Errors
    /// Returns [`WireProtocolError::Http`] with [`HttpError::HeaderInjection`] if the token is
    /// empty, exceeds [`MAX_OUTBOUND_BEARER_TOKEN_BYTES`], or contains any byte outside
    /// `0x21..=0x7E`.
    pub fn from_str_checked(raw: &str) -> Result<Self, WireProtocolError> {
        let raw_bytes = raw.as_bytes();
        if raw_bytes.is_empty()
            || raw_bytes.len() > MAX_OUTBOUND_BEARER_TOKEN_BYTES
            || !raw_bytes.iter().all(|&b| (0x21..=0x7E).contains(&b))
        {
            return Err(WireProtocolError::Http(HttpError::HeaderInjection));
        }
        let mut bytes = [0u8; MAX_OUTBOUND_BEARER_TOKEN_BYTES];
        bytes[..raw_bytes.len()].copy_from_slice(raw_bytes);
        Ok(Self {
            bytes,
            len: raw_bytes.len(),
        })
    }

    /// Constant-time verification of a raw candidate token slice over fixed
    /// [`MAX_OUTBOUND_BEARER_TOKEN_BYTES`] iterations (no early-exit timing side channel).
    #[must_use]
    pub fn verify_raw_token(&self, candidate: &[u8]) -> bool {
        let mut diff = usize::from(candidate.len() != self.len);
        let mut i = 0usize;
        while i < MAX_OUTBOUND_BEARER_TOKEN_BYTES {
            let expected_byte = self.bytes[i];
            let cand_byte = if i < candidate.len() { candidate[i] } else { 0 };
            let in_range = usize::from(i < self.len);
            let xor = usize::from(expected_byte ^ cand_byte) & in_range.wrapping_neg();
            diff |= core::hint::black_box(xor);
            i += 1;
        }
        core::hint::black_box(diff) == 0
    }

    #[inline]
    const fn auth_header_line_len(&self) -> usize {
        "Authorization: Bearer ".len() + self.len + "\r\n".len()
    }

    #[inline]
    fn write_auth_header_line(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(b"Authorization: Bearer ");
        out.extend_from_slice(&self.bytes[..self.len]);
        out.extend_from_slice(b"\r\n");
    }
}

impl Drop for ConfinedOutboundBearerToken {
    fn drop(&mut self) {
        liminika_liminal::scrub_bytes_in_place(&mut self.bytes);
        liminika_liminal::scrub_slot_in_place(&mut self.len, 0);
    }
}

impl fmt::Debug for ConfinedOutboundBearerToken {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(REDACTED_LABEL)
    }
}

impl fmt::Display for ConfinedOutboundBearerToken {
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
        liminika_liminal::scrub_slot_in_place(&mut self.zero_realloc_verified, false);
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
    /// Requested top-K logprob alternatives (`0..=20`, opt-in default `0`).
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
    /// Optional validated GBNF grammar for `/completion` or `/v1/chat/completions` constrained
    /// decoding.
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
            top_logprobs: 0,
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

    /// Sets sampling temperature from a bounded integer in thousandths
    /// (`0..=MAX_TEMPERATURE_MILLI`) so `zero_float` callers can configure temperature without
    /// floating-point literals.
    ///
    /// # Errors
    /// Returns [`WireProtocolError::InvalidRequest`] when `milli > MAX_TEMPERATURE_MILLI`.
    #[inline]
    pub fn set_temperature_milli(&mut self, milli: u32) -> Result<(), WireProtocolError> {
        if milli > MAX_TEMPERATURE_MILLI {
            return Err(WireProtocolError::InvalidRequest);
        }
        self.temperature = f64::from(milli) / 1_000.0;
        Ok(())
    }

    /// Builder variant of [`Self::set_temperature_milli`].
    ///
    /// # Errors
    /// Returns [`WireProtocolError::InvalidRequest`] when `milli > MAX_TEMPERATURE_MILLI`.
    #[inline]
    pub fn with_temperature_milli(mut self, milli: u32) -> Result<Self, WireProtocolError> {
        self.set_temperature_milli(milli)?;
        Ok(self)
    }

    /// Encodes the confined JSON wire body with `"cache_prompt": false` unconditionally enforced
    /// and exact pre-sized capacity (strictly zero heap reallocations or unzeroed intermediate
    /// prompt copies).
    pub fn encode_confined_body(&self) -> Result<ConfinedWireBody, WireProtocolError> {
        if self.max_tokens == 0 {
            return Err(WireProtocolError::InvalidRequest);
        }
        if !self
            .dialect
            .allows_confined_turn(self.allow_unverified_openai_dialect)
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

fn encode_request_json_exact(
    p: EncodeRequestParams<'_>,
) -> Result<(Vec<u8>, bool), WireProtocolError> {
    if !p.temperature.is_finite() || p.temperature < 0.0 {
        return Err(WireProtocolError::Json(JsonError::NonFiniteFloat));
    }
    if p.top_logprobs > 20 {
        return Err(WireProtocolError::InvalidRequest);
    }
    match p.dialect {
        WireDialect::NativeCompletion => {
            if let Some(prefill) = p.guided_prefill {
                validate_user_prefill_stitching(p.user_text, prefill)?;
            }
        }
        WireDialect::OpenAiChatCompletions => {
            if p.n_keep.is_some() || p.guided_prefill.is_some() {
                return Err(WireProtocolError::InvalidRequest);
            }
        }
        WireDialect::OpenAiChatCompletionsStandard => {
            if p.n_keep.is_some()
                || p.guided_prefill.is_some()
                || p.grammar.is_some()
                || p.slot_id.is_some()
            {
                return Err(WireProtocolError::InvalidRequest);
            }
        }
    }
    let normalized_temp = if p.temperature == 0.0 {
        0.0
    } else {
        p.temperature
    };
    let scalars = EncodedScalars {
        temp: format!("{normalized_temp}"),
        max_tok: p.max_tokens.to_string(),
        top_lp: p.top_logprobs.to_string(),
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
        WireDialect::OpenAiChatCompletions | WireDialect::OpenAiChatCompletionsStandard => {
            let emit_extensions = p.dialect == WireDialect::OpenAiChatCompletions;
            let effective_ctx = p.context_text.filter(|ctx| !ctx.trim().is_empty());
            out.push_str("\"model\":");
            push_json_escaped_str(out, p.model);
            out.push_str(",\"messages\":[");
            if let Some(sys) = p.system_text {
                out.push_str("{\"role\":\"system\",\"content\":");
                push_json_escaped_str(out, sys);
                out.push_str("},");
            }
            out.push_str("{\"role\":\"user\",\"content\":\"");
            if let Some(ctx) = effective_ctx {
                push_json_escaped_inner(out, ctx);
                if !p.user_text.is_empty() {
                    out.push_str("\\n\\n");
                }
            }
            push_json_escaped_inner(out, p.user_text);
            out.push_str("\"}]");
            out.push_str(",\"max_tokens\":");
            out.push_str(&scalars.max_tok);
            out.push_str(",\"temperature\":");
            out.push_str(&scalars.temp);
            out.push_str(",\"stream\":true");
            if p.top_logprobs > 0 {
                out.push_str(",\"logprobs\":true,\"top_logprobs\":");
                out.push_str(&scalars.top_lp);
            }
            if emit_extensions {
                out.push_str(",\"cache_prompt\":");
                out.push_str(scalars.cache);
                if let Some(ref slot) = scalars.slot {
                    out.push_str(",\"id_slot\":");
                    out.push_str(slot);
                }
            }
            push_optional_stop_and_seed(out, p.stop, scalars.seed.as_deref());
            if emit_extensions && let Some(grammar) = p.grammar {
                out.push_str(",\"grammar\":");
                push_json_escaped_str(out, grammar);
            }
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
        WireDialect::OpenAiChatCompletions | WireDialect::OpenAiChatCompletionsStandard => {
            let emit_extensions = p.dialect == WireDialect::OpenAiChatCompletions;
            let effective_ctx = p.context_text.filter(|ctx| !ctx.trim().is_empty());
            len += "\"model\":".len() + 2 + json_escaped_inner_len(p.model);
            len += ",\"messages\":[".len();
            if let Some(sys) = p.system_text {
                len += "{\"role\":\"system\",\"content\":".len()
                    + 2
                    + json_escaped_inner_len(sys)
                    + "},".len();
            }
            len += "{\"role\":\"user\",\"content\":\"".len();
            if let Some(ctx) = effective_ctx {
                len += json_escaped_inner_len(ctx);
                if !p.user_text.is_empty() {
                    len += "\\n\\n".len();
                }
            }
            len += json_escaped_inner_len(p.user_text) + "\"}]".len();
            len += ",\"max_tokens\":".len() + s.max_tok.len();
            len += ",\"temperature\":".len() + s.temp.len();
            len += ",\"stream\":true".len();
            if p.top_logprobs > 0 {
                len += ",\"logprobs\":true,\"top_logprobs\":".len() + s.top_lp.len();
            }
            if emit_extensions {
                len += ",\"cache_prompt\":".len() + s.cache.len();
                if let Some(ref slot) = s.slot {
                    len += ",\"id_slot\":".len() + slot.len();
                }
            }
            len += stop_and_seed_json_len(p.stop, s.seed.as_deref());
            if emit_extensions && let Some(grammar) = p.grammar {
                len += ",\"grammar\":".len() + 2 + json_escaped_inner_len(grammar);
            }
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
    auth: Option<&ConfinedOutboundBearerToken>,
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
    let auth_len = auth.map_or(0, ConfinedOutboundBearerToken::auth_header_line_len);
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
    if let Some(tok) = auth {
        tok.write_auth_header_line(&mut buf);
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
    use liminika_liminal::{
        POLICY_TAG_SECRET, POLICY_TAG_UNTRUSTED_IN, PolicyTag, RESTRICT_NO_EGRESS,
    };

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

        // OpenAI dialect accepts stop/seed/grammar/cache_prompt/id_slot with strictly single
        // system message + context prepended to user message, and rejects native-only
        // n_keep/guided_prefill.
        let mut oai_req = PublicCompletionRequest::new(
            target,
            WireDialect::OpenAiChatCompletions,
            PublicText::new("local"),
            PublicText::new("hi"),
        );
        oai_req.system_prompt = Some(PublicText::new("stable_sys"));
        oai_req.packed_context = Some(PublicPackedContext {
            text: PublicText::new("dynamic_ctx"),
            adopted: Vec::new(),
            used_bytes: 11,
            used_chars: 11,
            used_tokens: 1,
            dropped_over_budget: 0,
            effective_max_bytes: 64,
        });
        oai_req.slot_id = Some(0);
        oai_req.stop = stops;
        oai_req.seed = Some(99);
        oai_req.grammar = Some(grammar);
        let oai_wire = oai_req.encode_confined_wire_body(false).expect("oai ok");
        assert!(oai_wire.zero_realloc_verified());
        let oai_json = std::str::from_utf8(oai_wire.as_wire_bytes()).expect("utf8");
        assert_eq!(oai_json.matches("\"role\":\"system\"").count(), 1);
        assert_eq!(oai_json.matches("\"role\":\"user\"").count(), 1);
        assert!(oai_json.contains(concat!(
            "\"messages\":[{\"role\":\"system\",\"content\":\"stable_sys\"},",
            "{\"role\":\"user\",\"content\":\"dynamic_ctx\\n\\nhi\"}]"
        )));
        assert!(oai_json.contains("\"cache_prompt\":true"));
        assert!(oai_json.contains("\"id_slot\":0"));
        assert!(oai_json.contains("\"stop\":[\"\\nUser:\",\"###\"]"));
        assert!(oai_json.contains("\"seed\":99"));
        assert!(oai_json.contains("\"grammar\":\"root ::= \\\"yes\\\" | \\\"no\\\"\\n\""));

        // Blank context_text and absent system_prompt emit user-only message with zero system role.
        let mut oai_blank_ctx = PublicCompletionRequest::new(
            target,
            WireDialect::OpenAiChatCompletions,
            PublicText::new("local"),
            PublicText::new("only_user"),
        );
        oai_blank_ctx.packed_context = Some(PublicPackedContext {
            text: PublicText::new("   \n\t "),
            adopted: Vec::new(),
            used_bytes: 6,
            used_chars: 6,
            used_tokens: 0,
            dropped_over_budget: 0,
            effective_max_bytes: 64,
        });
        let oai_blank_wire = oai_blank_ctx
            .encode_confined_wire_body(false)
            .expect("blank ctx ok");
        assert!(oai_blank_wire.zero_realloc_verified());
        let oai_blank_json = std::str::from_utf8(oai_blank_wire.as_wire_bytes()).expect("utf8");
        assert_eq!(oai_blank_json.matches("\"role\":\"system\"").count(), 0);
        assert!(
            oai_blank_json.contains("\"messages\":[{\"role\":\"user\",\"content\":\"only_user\"}]")
        );

        // Explicit empty `Some("")` system prompt on OpenAI preserves `{"role":"system","content":""}`
        // transparently (zero reallocation, zero silent drop) so callers can suppress server-side
        // default template injection without hardcoding model branches.
        let mut oai_empty_sys = PublicCompletionRequest::new(
            target,
            WireDialect::OpenAiChatCompletions,
            PublicText::new("local"),
            PublicText::new("only_user"),
        );
        oai_empty_sys.system_prompt = Some(PublicText::new(""));
        let oai_empty_wire = oai_empty_sys
            .encode_confined_wire_body(false)
            .expect("empty sys ok");
        assert!(oai_empty_wire.zero_realloc_verified());
        let oai_empty_json = std::str::from_utf8(oai_empty_wire.as_wire_bytes()).expect("utf8");
        assert_eq!(oai_empty_json.matches("\"role\":\"system\"").count(), 1);
        assert!(oai_empty_json.contains(concat!(
            "\"messages\":[{\"role\":\"system\",\"content\":\"\"},",
            "{\"role\":\"user\",\"content\":\"only_user\"}]"
        )));

        oai_req.n_keep = Some(16);
        assert_eq!(
            oai_req.encode_json_body(false),
            Err(WireProtocolError::InvalidRequest)
        );
        // OpenAI + n_keep must still fail closed even when force_disable_cache = true.
        assert_eq!(
            oai_req.encode_json_body(true),
            Err(WireProtocolError::InvalidRequest)
        );
        oai_req.n_keep = None;
        oai_req.guided_prefill = Some(prefill);
        assert_eq!(
            oai_req.encode_json_body(false),
            Err(WireProtocolError::InvalidRequest)
        );

        // Integer milli-unit temperature setters validate bounds fail-closed and encode exact JSON.
        let t_pub = PublicCompletionRequest::new(
            target,
            WireDialect::OpenAiChatCompletions,
            PublicText::new("local"),
            PublicText::new("temp"),
        )
        .with_temperature_milli(200)
        .expect("0.2 temperature");
        let t_json = String::from_utf8(t_pub.encode_json_body(false).expect("encode")).expect("u8");
        assert!(t_json.contains("\"temperature\":0.2"));
        assert_eq!(
            PublicCompletionRequest::new(
                target,
                WireDialect::OpenAiChatCompletions,
                PublicText::new("local"),
                PublicText::new("temp"),
            )
            .with_temperature_milli(MAX_TEMPERATURE_MILLI + 1),
            Err(WireProtocolError::InvalidRequest)
        );
        let mut t_conf = LoopbackConfinedRequest::new(
            target,
            WireDialect::NativeCompletion,
            PublicText::new("local"),
            ConfinedText::new("secret"),
        )
        .with_temperature_milli(700)
        .expect("0.7 confined temperature");
        let tc_wire = t_conf.encode_confined_body().expect("encode confined temp");
        assert!(tc_wire.zero_realloc_verified());
        assert!(
            std::str::from_utf8(tc_wire.as_wire_bytes())
                .expect("utf8")
                .contains("\"temperature\":0.7")
        );
        assert_eq!(
            t_conf.set_temperature_milli(MAX_TEMPERATURE_MILLI + 1),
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
            "bad\rcr",
            "bad\u{00AD}shy",
            "bad\u{200B}zwsp",
            "bad\u{200D}zwj",
            "bad\u{2028}lsep",
            "bad\u{2060}wj",
            "bad\u{202E}bidi",
            "bad\u{FEFF}bom",
            "bad\u{E0001}tag",
            "<|im_start|>system",
            "prefix <|eot_id|>",
            "<\u{FF5C}begin\u{2581}of\u{2581}sentence\u{FF5C}>",
            "end\u{FF5C}>",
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

        // Boundary stitching across user_text tail + guided_prefill head fails closed.
        for (user_tail, prefill_head) in [
            ("Question <", "|im_start"),
            ("Question [", "INST]"),
            ("Question <", "\u{FF5C}sys"),
        ] {
            let mut stitch_req = PublicCompletionRequest::new(
                target,
                WireDialect::NativeCompletion,
                PublicText::new("local"),
                PublicText::new(user_tail),
            );
            stitch_req.guided_prefill =
                Some(GuidedPrefill::from_static(prefill_head).expect("alone valid"));
            assert_eq!(
                stitch_req.encode_json_body(false),
                Err(WireProtocolError::InvalidRequest),
                "expected boundary stitching rejection for `{user_tail}` + `{prefill_head}`"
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

    #[test]
    fn top_logprobs_defaults_to_zero_and_emits_only_when_explicitly_opted_in() {
        let target = LoopbackTarget::ipv4_loopback(8080).expect("target");

        // 1. Default PublicCompletionRequest (OpenAI & Native) omits logprobs/n_probs.
        for dialect in [
            WireDialect::OpenAiChatCompletions,
            WireDialect::OpenAiChatCompletionsStandard,
            WireDialect::NativeCompletion,
        ] {
            let mut req = PublicCompletionRequest::new(
                target,
                dialect,
                PublicText::new("local"),
                PublicText::new("ping"),
            );
            assert_eq!(req.top_logprobs, 0);
            let wire0 = req.encode_confined_wire_body(false).expect("encode 0");
            assert!(wire0.zero_realloc_verified());
            let json0 = std::str::from_utf8(wire0.as_wire_bytes()).expect("utf8");
            assert!(!json0.contains("\"logprobs\""));
            assert!(!json0.contains("\"top_logprobs\""));
            assert!(!json0.contains("\"n_probs\""));

            req.top_logprobs = 5;
            let wire5 = req.encode_confined_wire_body(false).expect("encode 5");
            assert!(wire5.zero_realloc_verified());
            let json5 = std::str::from_utf8(wire5.as_wire_bytes()).expect("utf8");
            match dialect {
                WireDialect::OpenAiChatCompletions | WireDialect::OpenAiChatCompletionsStandard => {
                    assert!(json5.contains("\"logprobs\":true,\"top_logprobs\":5"));
                }
                WireDialect::NativeCompletion => {
                    assert!(json5.contains("\"n_probs\":5"));
                }
            }
            req.top_logprobs = 21;
            assert_eq!(
                req.encode_json_body(false),
                Err(WireProtocolError::InvalidRequest)
            );
        }

        // 2. Default LoopbackConfinedRequest (Native & opt-in OpenAI) also defaults to 0.
        let mut conf_nat = LoopbackConfinedRequest::new(
            target,
            WireDialect::NativeCompletion,
            PublicText::new("local"),
            ConfinedText::new("secret"),
        );
        assert_eq!(conf_nat.top_logprobs, 0);
        let conf_wire0 = conf_nat.encode_confined_body().expect("conf native 0");
        assert!(conf_wire0.zero_realloc_verified());
        let conf_json0 = std::str::from_utf8(conf_wire0.as_wire_bytes()).expect("utf8");
        assert!(!conf_json0.contains("\"n_probs\""));
        assert!(!conf_json0.contains("\"top_logprobs\""));

        conf_nat.top_logprobs = 5;
        let conf_wire5 = conf_nat.encode_confined_body().expect("conf native 5");
        assert!(conf_wire5.zero_realloc_verified());
        let conf_json5 = std::str::from_utf8(conf_wire5.as_wire_bytes()).expect("utf8");
        assert!(conf_json5.contains("\"n_probs\":5"));

        let conf_oai = LoopbackConfinedRequest::new_openai_permanent_taint(
            target,
            PublicText::new("local"),
            ConfinedText::new("secret"),
        );
        assert_eq!(conf_oai.top_logprobs, 0);
        let oai_wire0 = conf_oai.encode_confined_body().expect("conf openai 0");
        assert!(oai_wire0.zero_realloc_verified());
        let oai_json0 = std::str::from_utf8(oai_wire0.as_wire_bytes()).expect("utf8");
        assert!(!oai_json0.contains("\"logprobs\""));
        assert!(!oai_json0.contains("\"top_logprobs\""));
    }

    #[test]
    fn standard_openai_dialect_emits_zero_server_extensions_and_rejects_confined_turns() {
        let target = LoopbackTarget::ipv4_loopback(8080).expect("target");
        let caps = WireDialect::OpenAiChatCompletionsStandard.capabilities();
        assert_eq!(caps.cache_suppression, liminika_liminal::Lacuna::Unobserved);
        assert_eq!(caps.slot_control, liminika_liminal::Lacuna::Unobserved);
        assert!(!caps.grammar_extension);
        assert_eq!(
            WireDialect::OpenAiChatCompletionsStandard.endpoint_path(),
            "/v1/chat/completions"
        );
        assert!(!WireDialect::OpenAiChatCompletionsStandard.allows_confined_turn(false));
        assert!(!WireDialect::OpenAiChatCompletionsStandard.allows_confined_turn(true));

        let mut pub_req = PublicCompletionRequest::new(
            target,
            WireDialect::OpenAiChatCompletionsStandard,
            PublicText::new("standard-model"),
            PublicText::new("hello standard"),
        );
        pub_req.system_prompt = Some(PublicText::new("sys"));
        pub_req.seed = Some(7);
        pub_req.stop = StopSequences::try_new(["END"]).expect("stop");
        pub_req.top_logprobs = 2;

        let wire = pub_req.encode_confined_wire_body(false).expect("standard");
        assert!(wire.zero_realloc_verified());
        let json = std::str::from_utf8(wire.as_wire_bytes()).expect("utf8");
        for forbidden in [
            "\"cache_prompt\"",
            "\"id_slot\"",
            "\"grammar\"",
            "\"n_keep\"",
            "\"n_probs\"",
        ] {
            assert!(
                !json.contains(forbidden),
                "unexpected extension key {forbidden} in {json}"
            );
        }
        assert!(json.contains("\"model\":\"standard-model\""));
        assert!(json.contains("\"messages\":["));
        assert!(json.contains("\"max_tokens\":256"));
        assert!(json.contains("\"stream\":true"));
        assert!(json.contains("\"logprobs\":true,\"top_logprobs\":2"));
        assert!(json.contains("\"stop\":[\"END\"]"));
        assert!(json.contains("\"seed\":7"));

        // Forced cache suppression cannot be encoded in standard OpenAI mode -> fail closed.
        assert_eq!(
            pub_req.encode_json_body(true),
            Err(WireProtocolError::ConfinedDialectUnsupported)
        );

        // Server-specific extensions fail closed on standard OpenAI mode.
        let mut with_slot = pub_req.clone();
        with_slot.slot_id = Some(0);
        assert_eq!(
            with_slot.encode_json_body(false),
            Err(WireProtocolError::InvalidRequest)
        );
        let mut with_grammar = pub_req.clone();
        with_grammar.grammar = Some(GbnfGrammar::try_new("root ::= \"ok\"").expect("grammar"));
        assert_eq!(
            with_grammar.encode_json_body(false),
            Err(WireProtocolError::InvalidRequest)
        );
        let mut with_n_keep = pub_req.clone();
        with_n_keep.n_keep = Some(4);
        assert_eq!(
            with_n_keep.encode_json_body(false),
            Err(WireProtocolError::InvalidRequest)
        );
        let mut with_prefill = pub_req;
        with_prefill.guided_prefill = Some(GuidedPrefill::from_static("A:").expect("prefill"));
        assert_eq!(
            with_prefill.encode_json_body(false),
            Err(WireProtocolError::InvalidRequest)
        );

        // Confined requests on standard OpenAI fail closed EVEN if `allow_unverified_openai_dialect`
        // is forced `true`.
        let mut conf_req = LoopbackConfinedRequest::new(
            target,
            WireDialect::OpenAiChatCompletionsStandard,
            PublicText::new("standard-model"),
            ConfinedText::new("CONFIDENTIAL-SECRET"),
        );
        assert_eq!(
            conf_req.encode_confined_body().unwrap_err(),
            WireProtocolError::ConfinedDialectUnsupported
        );
        conf_req.allow_unverified_openai_dialect = true;
        assert_eq!(
            conf_req.encode_confined_body().unwrap_err(),
            WireProtocolError::ConfinedDialectUnsupported
        );
    }
}
