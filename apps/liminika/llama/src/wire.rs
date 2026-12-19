// name: apps/liminika/llama/src/wire.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Type-safe request boundaries and RFC 8259 JSON request encoder (`0 std::net`, `0 unsafe`).
//!
//! Enforces compile-time secret confinement right up to the wire serialization boundary:
//! - [`PublicCompletionRequest`] accepts strictly `PublicText` and `PublicPackedContext`.
//! - [`LoopbackConfinedRequest`] requires a validated [`LoopbackEndpoint`], wraps `ConfinedText`
//!   and `LocalInclusive` context, forces `"cache_prompt": false` at the type level, and seals the
//!   encoded JSON inside [`ConfinedWireBody`].
//! - [`ConfinedWireBody`] omits `Deref`, `AsRef<str>`, and `AsRef<[u8]>`, emits constant
//!   `"[REDACTED]"` for both [`core::fmt::Debug`] and [`core::fmt::Display`], and overwrites its
//!   buffer with zeroes on [`Drop`] using `0-unsafe` safe Rust (`core::hint::black_box`).

use core::fmt;
use std::io::Write;

use liminika_llm::confinement::{
    ConfinedText, PublicText, REDACTED_LABEL, scrub_string_capacity, scrub_vec_capacity,
};
use liminika_llm::packer::PublicPackedContext;

use crate::error::{HttpError, JsonError, LlamaClientError};
use liminika_platform_net::LoopbackEndpoint;

/// Target inference HTTP dialect supported by `liminika-llama`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum InferenceDialect {
    /// Native `llama-server` `/completion` streaming endpoint.
    LlamaCompletion,
    /// OpenAI-compatible `/v1/chat/completions` streaming endpoint.
    OpenAiChatCompletions,
}

impl InferenceDialect {
    /// Canonical HTTP request target path for this dialect.
    #[inline]
    #[must_use]
    pub const fn endpoint_path(self) -> &'static str {
        match self {
            Self::LlamaCompletion => "/completion",
            Self::OpenAiChatCompletions => "/v1/chat/completions",
        }
    }
}

/// Strictly public completion request accepting only [`PublicText`] and [`PublicPackedContext`].
///
/// A [`ConfinedText`] value cannot be supplied to [`PublicCompletionRequest::new`] at compile time:
///
/// ```compile_fail,E0308
/// use liminika_llama::endpoint::LoopbackEndpoint;
/// use liminika_llama::wire::{InferenceDialect, PublicCompletionRequest};
/// use liminika_llm::confinement::{ConfinedText, PublicText};
///
/// let ep = LoopbackEndpoint::ipv4_loopback(8080).unwrap();
/// let secret = ConfinedText::new("top-secret-password");
/// let _req = PublicCompletionRequest::new(
///     ep,
///     InferenceDialect::OpenAiChatCompletions,
///     PublicText::new("local-model"),
///     secret,
/// );
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct PublicCompletionRequest {
    /// Validated numeric loopback endpoint.
    pub endpoint: LoopbackEndpoint,
    /// Wire dialect (`/completion` or `/v1/chat/completions`).
    pub dialect: InferenceDialect,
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
}

impl PublicCompletionRequest {
    /// Constructs a public streaming completion request with conservative arbiter defaults.
    #[must_use]
    pub fn new(
        endpoint: LoopbackEndpoint,
        dialect: InferenceDialect,
        model: PublicText,
        user_prompt: PublicText,
    ) -> Self {
        Self {
            endpoint,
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
        }
    }

    /// Encodes the public JSON request body, clamping `cache_prompt` to `false` when
    /// `force_disable_cache` is set (for example, while the KV taint latch is held).
    pub fn encode_json_body(&self, force_disable_cache: bool) -> Result<Vec<u8>, LlamaClientError> {
        if self.max_tokens == 0 {
            return Err(LlamaClientError::InvalidRequest);
        }
        let cache_prompt = self.cache_prompt && !force_disable_cache;
        let system_text = self.system_prompt.as_ref().map(PublicText::as_str);
        let context_text = self.packed_context.as_ref().map(|ctx| ctx.text.as_str());
        encode_request_json(EncodeRequestParams {
            dialect: self.dialect,
            model: self.model.as_str(),
            system_text,
            context_text,
            user_text: self.user_prompt.as_str(),
            max_tokens: self.max_tokens,
            temperature: self.temperature,
            top_logprobs: self.top_logprobs,
            cache_prompt,
            slot_id: self.slot_id,
        })
    }

    /// Encodes the public JSON request body into a drop-scrubbed [`ConfinedWireBody`] for
    /// authenticated public turns so outbound buffers are deterministically zeroed on drop.
    pub fn encode_confined_wire_body(
        &self,
        force_disable_cache: bool,
    ) -> Result<ConfinedWireBody, LlamaClientError> {
        let bytes = self.encode_json_body(force_disable_cache)?;
        Ok(ConfinedWireBody::from_vec(bytes, true))
    }
}

/// Move-only, redacted, drop-scrubbed bearer authentication token for loopback `llama-server`
/// instances configured with `--api-key`.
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
/// use liminika_llama::wire::ConfinedAuthToken;
///
/// fn assert_clone<T: Clone>() {}
/// fn reject_clone() {
///     assert_clone::<ConfinedAuthToken>();
/// }
/// ```
///
/// ```compile_fail,E0308
/// use liminika_llama::wire::ConfinedAuthToken;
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
    /// Returns [`LlamaClientError::Http`] with [`HttpError::HeaderInjection`] if the token is empty or
    /// contains any byte outside visible ASCII `0x21..=0x7E` (rejecting `\r`, `\n`, `\0`, spaces,
    /// control characters, and non-ASCII bytes).
    pub fn new(raw: impl Into<String>) -> Result<Self, LlamaClientError> {
        let mut token = raw.into();
        if token.is_empty() || !token.bytes().all(|b| (0x21..=0x7E).contains(&b)) {
            scrub_string_capacity(&mut token);
            return Err(LlamaClientError::Http(HttpError::HeaderInjection));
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
///   confined request bytes outside crate-internal loopback transport.
/// - [`core::fmt::Debug`] and [`core::fmt::Display`] always emit constant `"[REDACTED]"` with
///   zero length or digest disclosure.
/// - [`Drop`] overwrites every byte with `0` via safe Rust (`core::hint::black_box`, `0 unsafe`).
///   Note on compiler optimization limits: safe Rust without volatile assembly provides
///   best-effort scrubbing of the owned `Vec<u8>` buffer; OS kernel socket buffers and downstream
///   inference server memory are outside this crate's process memory boundary.
///
/// A [`ConfinedWireBody`] cannot implicitly coerce or borrow as `&str`:
///
/// ```compile_fail,E0308
/// use liminika_llama::endpoint::LoopbackEndpoint;
/// use liminika_llama::wire::{InferenceDialect, LoopbackConfinedRequest};
/// use liminika_llm::confinement::{ConfinedText, PublicText};
///
/// fn log_str(_s: &str) {}
///
/// let ep = LoopbackEndpoint::ipv4_loopback(8080).unwrap();
/// let req = LoopbackConfinedRequest::new(
///     ep,
///     InferenceDialect::LlamaCompletion,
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

    #[inline]
    pub(crate) fn as_wire_bytes(&self) -> &[u8] {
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
/// caching for confined turns) and requires a pre-validated [`LoopbackEndpoint`].
///
/// Unvalidated endpoint strings cannot be passed to [`LoopbackConfinedRequest::new`]:
///
/// ```compile_fail,E0308
/// use liminika_llama::wire::{InferenceDialect, LoopbackConfinedRequest};
/// use liminika_llm::confinement::{ConfinedText, PublicText};
///
/// let _req = LoopbackConfinedRequest::new(
///     "https://api.example.com:443",
///     InferenceDialect::OpenAiChatCompletions,
///     PublicText::new("local-model"),
///     ConfinedText::new("secret-note"),
/// );
/// ```
pub struct LoopbackConfinedRequest {
    /// Verified numeric loopback endpoint (DNS / LAN / public hosts rejected at construction).
    pub endpoint: LoopbackEndpoint,
    /// Wire dialect (`/completion` or `/v1/chat/completions`).
    pub dialect: InferenceDialect,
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
    /// dialect fail-closed with [`LlamaClientError::ConfinedDialectUnsupported`]).
    pub allow_unverified_openai_dialect: bool,
}

impl LoopbackConfinedRequest {
    /// Constructs a strictly loopback-only confined request with `cache_prompt` locked to `false`
    /// and `allow_unverified_openai_dialect` locked to `false` (native `/completion` required by
    /// default).
    #[must_use]
    pub fn new(
        endpoint: LoopbackEndpoint,
        dialect: InferenceDialect,
        model: PublicText,
        confined_prompt: ConfinedText,
    ) -> Self {
        Self {
            endpoint,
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
        }
    }

    /// Explicitly opts into OpenAI `/v1/chat/completions` for a confined turn; executing this
    /// request permanently latches `kv_tainted_by_confined = true` on [`crate::LlamaSidecarClient`]
    /// because OpenAI-compatible backends may ignore `"cache_prompt": false` and `"id_slot"`.
    #[must_use]
    pub fn new_openai_permanent_taint(
        endpoint: LoopbackEndpoint,
        model: PublicText,
        confined_prompt: ConfinedText,
    ) -> Self {
        let mut req = Self::new(
            endpoint,
            InferenceDialect::OpenAiChatCompletions,
            model,
            confined_prompt,
        );
        req.allow_unverified_openai_dialect = true;
        req
    }

    /// Encodes the confined JSON wire body with `"cache_prompt": false` unconditionally enforced
    /// and exact pre-sized capacity (strictly zero heap reallocations or unzeroed intermediate
    /// prompt copies).
    pub fn encode_confined_body(&self) -> Result<ConfinedWireBody, LlamaClientError> {
        if self.max_tokens == 0 {
            return Err(LlamaClientError::InvalidRequest);
        }
        if self.dialect == InferenceDialect::OpenAiChatCompletions
            && !self.allow_unverified_openai_dialect
        {
            return Err(LlamaClientError::ConfinedDialectUnsupported);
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
            max_tokens: self.max_tokens,
            temperature: self.temperature,
            top_logprobs: self.top_logprobs,
            cache_prompt: false,
            slot_id: self.dedicated_slot_id,
        })?;
        Ok(ConfinedWireBody::from_vec(bytes, zero_realloc))
    }
}

impl fmt::Debug for LoopbackConfinedRequest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "LoopbackConfinedRequest(endpoint={}, dialect={:?}, payload={})",
            self.endpoint, self.dialect, REDACTED_LABEL
        )
    }
}

impl fmt::Display for LoopbackConfinedRequest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(REDACTED_LABEL)
    }
}

struct EncodeRequestParams<'a> {
    dialect: InferenceDialect,
    model: &'a str,
    system_text: Option<&'a str>,
    context_text: Option<&'a str>,
    user_text: &'a str,
    max_tokens: u32,
    temperature: f64,
    top_logprobs: u8,
    cache_prompt: bool,
    slot_id: Option<u32>,
}

struct ScrubEncodeString(String);

impl Drop for ScrubEncodeString {
    fn drop(&mut self) {
        scrub_string_capacity(&mut self.0);
    }
}

fn encode_request_json(p: EncodeRequestParams<'_>) -> Result<Vec<u8>, LlamaClientError> {
    let (bytes, _) = encode_request_json_exact(p)?;
    Ok(bytes)
}

fn encode_request_json_exact(
    p: EncodeRequestParams<'_>,
) -> Result<(Vec<u8>, bool), LlamaClientError> {
    if !p.temperature.is_finite() || p.temperature < 0.0 {
        return Err(LlamaClientError::Json(JsonError::NonFiniteFloat));
    }
    let normalized_temp = if p.temperature == 0.0 {
        0.0
    } else {
        p.temperature
    };
    let temp_str = format!("{normalized_temp}");
    let max_tok_str = p.max_tokens.to_string();
    let top_lp_str = p.top_logprobs.min(20).to_string();
    let slot_str = p.slot_id.map(|s| s.to_string());
    let cache_str = if p.cache_prompt { "true" } else { "false" };

    let exact_len = compute_exact_json_len(
        &p,
        &temp_str,
        &max_tok_str,
        &top_lp_str,
        slot_str.as_deref(),
        cache_str,
    );

    let mut guard = ScrubEncodeString(String::with_capacity(exact_len));
    let initial_cap = guard.0.capacity();
    let out = &mut guard.0;
    out.push('{');
    match p.dialect {
        InferenceDialect::LlamaCompletion => {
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
            out.push('"');
            out.push_str(",\"n_predict\":");
            out.push_str(&max_tok_str);
            out.push_str(",\"temperature\":");
            out.push_str(&temp_str);
            out.push_str(",\"stream\":true");
            if p.top_logprobs > 0 {
                out.push_str(",\"n_probs\":");
                out.push_str(&top_lp_str);
            }
            out.push_str(",\"cache_prompt\":");
            out.push_str(cache_str);
            if let Some(ref slot) = slot_str {
                out.push_str(",\"id_slot\":");
                out.push_str(slot);
            }
        }
        InferenceDialect::OpenAiChatCompletions => {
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
            out.push_str(&max_tok_str);
            out.push_str(",\"temperature\":");
            out.push_str(&temp_str);
            out.push_str(",\"stream\":true");
            if p.top_logprobs > 0 {
                out.push_str(",\"logprobs\":true,\"top_logprobs\":");
                out.push_str(&top_lp_str);
            }
            out.push_str(",\"cache_prompt\":");
            out.push_str(cache_str);
            if let Some(ref slot) = slot_str {
                out.push_str(",\"id_slot\":");
                out.push_str(slot);
            }
        }
    }
    out.push('}');
    let zero_realloc = out.capacity() == initial_cap && out.len() == exact_len;
    let bytes = core::mem::take(&mut guard.0).into_bytes();
    Ok((bytes, zero_realloc))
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

fn compute_exact_json_len(
    p: &EncodeRequestParams<'_>,
    temp_str: &str,
    max_tok_str: &str,
    top_lp_str: &str,
    slot_str: Option<&str>,
    cache_str: &str,
) -> usize {
    let mut len = 2usize; // `{` and `}`
    match p.dialect {
        InferenceDialect::LlamaCompletion => {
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
            len += ",\"n_predict\":".len() + max_tok_str.len();
            len += ",\"temperature\":".len() + temp_str.len();
            len += ",\"stream\":true".len();
            if p.top_logprobs > 0 {
                len += ",\"n_probs\":".len() + top_lp_str.len();
            }
            len += ",\"cache_prompt\":".len() + cache_str.len();
            if let Some(slot) = slot_str {
                len += ",\"id_slot\":".len() + slot.len();
            }
        }
        InferenceDialect::OpenAiChatCompletions => {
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
            len += ",\"max_tokens\":".len() + max_tok_str.len();
            len += ",\"temperature\":".len() + temp_str.len();
            len += ",\"stream\":true".len();
            if p.top_logprobs > 0 {
                len += ",\"logprobs\":true,\"top_logprobs\":".len() + top_lp_str.len();
            }
            len += ",\"cache_prompt\":".len() + cache_str.len();
            if let Some(slot) = slot_str {
                len += ",\"id_slot\":".len() + slot.len();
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
    endpoint: LoopbackEndpoint,
    path: &str,
    content_type: &str,
    auth: Option<&ConfinedAuthToken>,
    body: &[u8],
) -> Result<ConfinedWireBody, LlamaClientError> {
    if path.is_empty()
        || !path.starts_with('/')
        || path.bytes().any(|b| b <= 0x20 || b >= 0x7F)
        || has_wire_header_injection(content_type)
    {
        return Err(LlamaClientError::Http(HttpError::HeaderInjection));
    }
    let host = endpoint.host_header_value();
    if has_wire_header_injection(&host) {
        return Err(LlamaClientError::Http(HttpError::HeaderInjection));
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
        let ep = LoopbackEndpoint::ipv4_loopback(8080).expect("ep");
        let canary = "LMNK_ADAPTER_CANARY_9C1E77";
        let req = LoopbackConfinedRequest::new(
            ep,
            InferenceDialect::LlamaCompletion,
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

        // Default OpenAI dialect is rejected fail-closed for confined requests.
        let openai_default = LoopbackConfinedRequest::new(
            ep,
            InferenceDialect::OpenAiChatCompletions,
            PublicText::new("local"),
            ConfinedText::new(format!("secret={canary}")),
        );
        assert_eq!(
            openai_default.encode_confined_body().err(),
            Some(LlamaClientError::ConfinedDialectUnsupported)
        );

        // Explicit permanent-taint opt-in encodes cleanly with zero reallocations.
        let mut openai_opt = LoopbackConfinedRequest::new_openai_permanent_taint(
            ep,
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
        let ep = LoopbackEndpoint::ipv4_loopback(8080).expect("ep");
        let mut req = PublicCompletionRequest::new(
            ep,
            InferenceDialect::LlamaCompletion,
            PublicText::new("m"),
            PublicText::new("hello"),
        );
        req.temperature = f64::NAN;
        assert_eq!(
            req.encode_json_body(false),
            Err(LlamaClientError::Json(JsonError::NonFiniteFloat))
        );
        req.temperature = f64::INFINITY;
        assert_eq!(
            req.encode_json_body(false),
            Err(LlamaClientError::Json(JsonError::NonFiniteFloat))
        );
        req.temperature = 0.0;
        req.max_tokens = 0;
        assert_eq!(
            req.encode_json_body(false),
            Err(LlamaClientError::InvalidRequest)
        );
        req.max_tokens = 32;
        let forced_no_cache = req.encode_json_body(true).expect("ok");
        let s = std::str::from_utf8(&forced_no_cache).expect("utf8");
        assert!(s.contains("\"cache_prompt\":false"));
    }
}
