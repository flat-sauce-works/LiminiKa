// name: bridges/llama/src/wire.rs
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
use core::hint::black_box;

use liminika_llm::confinement::{ConfinedText, PublicText, REDACTED_LABEL};
use liminika_llm::packer::PublicPackedContext;

use crate::endpoint::LoopbackEndpoint;
use crate::error::{BridgeError, JsonError};

/// Target inference HTTP dialect supported by `liminika-bridge-llama`.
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
/// use liminika_bridge_llama::endpoint::LoopbackEndpoint;
/// use liminika_bridge_llama::wire::{InferenceDialect, PublicCompletionRequest};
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
    /// Constructs a public streaming completion request with conservative Gray-Box defaults.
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
    pub fn encode_json_body(&self, force_disable_cache: bool) -> Result<Vec<u8>, BridgeError> {
        if self.max_tokens == 0 {
            return Err(BridgeError::InvalidRequest);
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
/// use liminika_bridge_llama::endpoint::LoopbackEndpoint;
/// use liminika_bridge_llama::wire::{InferenceDialect, LoopbackConfinedRequest};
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
}

impl ConfinedWireBody {
    #[inline]
    pub(crate) fn from_vec(bytes: Vec<u8>) -> Self {
        Self { bytes }
    }

    #[inline]
    pub(crate) fn as_wire_bytes(&self) -> &[u8] {
        &self.bytes
    }
}

impl Drop for ConfinedWireBody {
    fn drop(&mut self) {
        self.bytes.fill(0);
        let _ = black_box(self.bytes.as_slice());
        self.bytes.clear();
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

/// Strictly loopback-bound request wrapper for [`ConfinedText`] payloads.
///
/// Forces `"cache_prompt": false` unconditionally at the type level (no setter can enable prompt
/// caching for confined turns) and requires a pre-validated [`LoopbackEndpoint`].
///
/// Unvalidated endpoint strings cannot be passed to [`LoopbackConfinedRequest::new`]:
///
/// ```compile_fail,E0308
/// use liminika_bridge_llama::wire::{InferenceDialect, LoopbackConfinedRequest};
/// use liminika_llm::confinement::{ConfinedText, PublicText};
///
/// let _req = LoopbackConfinedRequest::new(
///     "https://api.example.com:443",
///     InferenceDialect::OpenAiChatCompletions,
///     PublicText::new("local-model"),
///     ConfinedText::new("secret-note"),
/// );
/// ```
#[derive(Clone)]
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
}

impl LoopbackConfinedRequest {
    /// Constructs a strictly loopback-only confined request with `cache_prompt` locked to `false`.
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
        }
    }

    /// Encodes the confined JSON wire body with `"cache_prompt": false` unconditionally enforced.
    pub fn encode_confined_body(&self) -> Result<ConfinedWireBody, BridgeError> {
        if self.max_tokens == 0 {
            return Err(BridgeError::InvalidRequest);
        }
        let system_text = self.system_prompt.as_ref().map(PublicText::as_str);
        let context_text = self
            .confined_context
            .as_ref()
            .map(ConfinedText::expose_confined_str);
        let bytes = encode_request_json(EncodeRequestParams {
            dialect: self.dialect,
            model: self.model.as_str(),
            system_text,
            context_text,
            user_text: self.confined_prompt.expose_confined_str(),
            max_tokens: self.max_tokens,
            temperature: self.temperature,
            top_logprobs: self.top_logprobs,
            cache_prompt: false,
            slot_id: self.dedicated_slot_id,
        })?;
        Ok(ConfinedWireBody::from_vec(bytes))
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

fn encode_request_json(p: EncodeRequestParams<'_>) -> Result<Vec<u8>, BridgeError> {
    if !p.temperature.is_finite() || p.temperature < 0.0 {
        return Err(BridgeError::Json(JsonError::NonFiniteFloat));
    }
    let mut out = String::with_capacity(256 + p.user_text.len());
    out.push('{');
    match p.dialect {
        InferenceDialect::LlamaCompletion => {
            out.push_str("\"prompt\":");
            let combined = compose_completion_prompt(p.system_text, p.context_text, p.user_text);
            push_json_escaped_str(&mut out, &combined);
            out.push_str(",\"n_predict\":");
            out.push_str(&p.max_tokens.to_string());
            out.push_str(",\"temperature\":");
            push_json_finite_f64(&mut out, p.temperature)?;
            out.push_str(",\"stream\":true");
            if p.top_logprobs > 0 {
                out.push_str(",\"n_probs\":");
                out.push_str(&p.top_logprobs.min(20).to_string());
            }
            out.push_str(",\"cache_prompt\":");
            out.push_str(if p.cache_prompt { "true" } else { "false" });
            if let Some(slot) = p.slot_id {
                out.push_str(",\"id_slot\":");
                out.push_str(&slot.to_string());
            }
        }
        InferenceDialect::OpenAiChatCompletions => {
            out.push_str("\"model\":");
            push_json_escaped_str(&mut out, p.model);
            out.push_str(",\"messages\":[");
            let mut need_comma = false;
            if let Some(sys) = p.system_text
                && !sys.is_empty()
            {
                out.push_str("{\"role\":\"system\",\"content\":");
                push_json_escaped_str(&mut out, sys);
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
                push_json_escaped_str(&mut out, ctx);
                out.push('}');
                need_comma = true;
            }
            if need_comma {
                out.push(',');
            }
            out.push_str("{\"role\":\"user\",\"content\":");
            push_json_escaped_str(&mut out, p.user_text);
            out.push_str("}]");
            out.push_str(",\"max_tokens\":");
            out.push_str(&p.max_tokens.to_string());
            out.push_str(",\"temperature\":");
            push_json_finite_f64(&mut out, p.temperature)?;
            out.push_str(",\"stream\":true");
            if p.top_logprobs > 0 {
                out.push_str(",\"logprobs\":true,\"top_logprobs\":");
                out.push_str(&p.top_logprobs.min(20).to_string());
            }
            out.push_str(",\"cache_prompt\":");
            out.push_str(if p.cache_prompt { "true" } else { "false" });
            if let Some(slot) = p.slot_id {
                out.push_str(",\"id_slot\":");
                out.push_str(&slot.to_string());
            }
        }
    }
    out.push('}');
    Ok(out.into_bytes())
}

fn compose_completion_prompt(
    system_text: Option<&str>,
    context_text: Option<&str>,
    user_text: &str,
) -> String {
    let mut combined = String::new();
    if let Some(sys) = system_text
        && !sys.is_empty()
    {
        combined.push_str(sys);
        combined.push_str("\n\n");
    }
    if let Some(ctx) = context_text
        && !ctx.is_empty()
    {
        combined.push_str(ctx);
        combined.push_str("\n\n");
    }
    combined.push_str(user_text);
    combined
}

/// Appends `s` as an RFC 8259 JSON string literal, escaping `\"`, `\\`, and all ASCII control
/// characters `0x00..=0x1F`.
pub(crate) fn push_json_escaped_str(out: &mut String, s: &str) {
    out.push('"');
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
    out.push('"');
}

fn push_json_finite_f64(out: &mut String, val: f64) -> Result<(), BridgeError> {
    if !val.is_finite() {
        return Err(BridgeError::Json(JsonError::NonFiniteFloat));
    }
    let normalized = if val == 0.0 { 0.0 } else { val };
    out.push_str(&format!("{normalized}"));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn confined_wire_body_redacts_debug_display_and_forces_cache_prompt_false() {
        let ep = LoopbackEndpoint::ipv4_loopback(8080).expect("ep");
        let canary = "LMNK_BRIDGE_CANARY_9C1E77";
        let req = LoopbackConfinedRequest::new(
            ep,
            InferenceDialect::OpenAiChatCompletions,
            PublicText::new("local"),
            ConfinedText::new(format!("secret={canary}\x00\x07\n\"\\")),
        );
        assert!(!format!("{req:?}").contains(canary));
        assert_eq!(format!("{req}"), REDACTED_LABEL);

        let body = req.encode_confined_body().expect("encode");
        assert_eq!(format!("{body:?}"), REDACTED_LABEL);
        assert_eq!(format!("{body}"), REDACTED_LABEL);
        let text = std::str::from_utf8(body.as_wire_bytes()).expect("utf8");
        assert!(text.contains("\"cache_prompt\":false"));
        assert!(text.contains("\\u0000"));
        assert!(text.contains("\\u0007"));
        assert!(text.contains("\\n\\\"\\\\"));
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
            Err(BridgeError::Json(JsonError::NonFiniteFloat))
        );
        req.temperature = f64::INFINITY;
        assert_eq!(
            req.encode_json_body(false),
            Err(BridgeError::Json(JsonError::NonFiniteFloat))
        );
        req.temperature = 0.0;
        req.max_tokens = 0;
        assert_eq!(
            req.encode_json_body(false),
            Err(BridgeError::InvalidRequest)
        );
        req.max_tokens = 32;
        let forced_no_cache = req.encode_json_body(true).expect("ok");
        let s = std::str::from_utf8(&forced_no_cache).expect("utf8");
        assert!(s.contains("\"cache_prompt\":false"));
    }
}
