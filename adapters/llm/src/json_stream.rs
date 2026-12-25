// name: adapters/llm/src/json_stream.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Zero-DOM RFC 8259 streaming JSON extractor for native `/completion` and OpenAI
//! `/v1/chat/completions` SSE chunks (`0 std::net`, `0 unsafe`, `0` external deps, WASM).
//!
//! Extracts [`TokenEvent`] directly in a single recursive-descent pass without constructing an
//! intermediate JSON DOM tree, while enforcing:
//! - Hard nesting depth ceiling (`MAX_JSON_DEPTH = 32`),
//! - Strict RFC 8259 number lexing plus `is_finite()` validation (rejects `NaN` / `Infinity`),
//! - Full `\uXXXX` UTF-16 surrogate-pair decoding and fail-closed rejection of lone surrogates.

use crate::confinement::{push_str_scrubbing, scrub_string_capacity};
use crate::wire_error::{JsonError, WireDialect};

/// Zero-allocation borrowed JSON string slice with an RAII drop-scrubbing owned fallback strictly
/// when backslash escapes require heap unescaping.
enum ScrubbedStr<'a> {
    Borrowed(&'a str),
    Owned(String),
}

impl AsRef<str> for ScrubbedStr<'_> {
    #[inline]
    fn as_ref(&self) -> &str {
        match self {
            Self::Borrowed(s) => s,
            Self::Owned(s) => s.as_str(),
        }
    }
}

impl PartialEq<&str> for ScrubbedStr<'_> {
    #[inline]
    fn eq(&self, other: &&str) -> bool {
        self.as_ref() == *other
    }
}

impl Drop for ScrubbedStr<'_> {
    fn drop(&mut self) {
        if let Self::Owned(s) = self {
            scrub_string_capacity(s);
        }
    }
}

/// Hard JSON object/array nesting ceiling enforced on every streaming chunk.
pub const MAX_JSON_DEPTH: usize = 32;

/// Maximum top-K logprob entries retained per token event.
pub const MAX_TOP_LOGPROBS: usize = 20;

/// Normalized terminal completion reason decoded from either supported dialect.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FinishReason {
    /// Model emitted a natural stop token or stop sequence.
    Stop,
    /// Generation reached the requested token limit.
    Length,
    /// Downstream server content filter halted generation.
    ContentFilter,
    /// Downstream server stopped to request tool invocation.
    ToolCalls,
    /// Any other non-null server-specific terminal reason.
    Other,
}

/// Finite server-reported timing metrics decoded from a native completion `"timings"` object.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct ServerTimings {
    /// Prompt evaluation wall time in milliseconds.
    pub prompt_ms: Option<f64>,
    /// Token generation wall time in milliseconds.
    pub predicted_ms: Option<f64>,
    /// Mean milliseconds per generated token.
    pub predicted_per_token_ms: Option<f64>,
    /// Mean generated tokens per second.
    pub predicted_per_second: Option<f64>,
}

/// Normalized single-chunk streaming event extracted without a JSON DOM tree.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct TokenEvent {
    /// Incremental UTF-8 text fragment emitted for this token chunk.
    pub text: String,
    /// Selected token log-probability when supplied by the server.
    pub logprob: Option<f64>,
    /// Top-K candidate log-probabilities (`<= MAX_TOP_LOGPROBS`) for entropy/margin analysis.
    pub top_logprobs: Vec<f64>,
    /// Terminal completion reason when this chunk closes the stream.
    pub finish_reason: Option<FinishReason>,
    /// `true` when synthesized from an SSE `data: [DONE]` sentinel.
    pub is_done_marker: bool,
    /// Optional server-reported KV slot identifier (`"id_slot"` or `"slot_id"`), including `-1`.
    pub id_slot: Option<i64>,
    /// Optional finite server-reported timing telemetry (`"timings"`).
    pub timings: Option<ServerTimings>,
}

impl TokenEvent {
    /// Overwrites owned token text and top-logprob buffers with zeroes across their allocated
    /// capacity (`0 unsafe`) so confined response fragments leave no residual bytes on drop.
    pub fn scrub(&mut self) {
        scrub_string_capacity(&mut self.text);
        self.top_logprobs.fill(0.0);
        let _ = core::hint::black_box(&self.top_logprobs);
        self.top_logprobs.clear();
        self.logprob = None;
    }
}

struct ScrubEventGuard {
    ev: TokenEvent,
    armed: bool,
}

impl ScrubEventGuard {
    fn new() -> Self {
        Self {
            ev: TokenEvent::default(),
            armed: true,
        }
    }

    fn event_mut(&mut self) -> &mut TokenEvent {
        &mut self.ev
    }

    fn into_inner(mut self) -> TokenEvent {
        self.armed = false;
        core::mem::take(&mut self.ev)
    }
}

impl Drop for ScrubEventGuard {
    fn drop(&mut self) {
        if self.armed {
            self.ev.scrub();
        }
    }
}

/// Parses one SSE JSON data payload directly into a normalized [`TokenEvent`] for `dialect`.
pub fn parse_sse_json_event(dialect: WireDialect, payload: &[u8]) -> Result<TokenEvent, JsonError> {
    let text = core::str::from_utf8(payload).map_err(|e| JsonError::InvalidUtf8 {
        offset: e.valid_up_to(),
    })?;
    let mut cursor = JsonCursor::new(text);
    let mut guard = ScrubEventGuard::new();
    cursor.skip_ws();
    match dialect {
        WireDialect::OpenAiChatCompletions => cursor.parse_openai_root(0, guard.event_mut())?,
        WireDialect::NativeCompletion => {
            cursor.parse_native_completion_root(0, guard.event_mut())?
        }
    }
    cursor.skip_ws();
    if !cursor.is_eof() {
        return Err(JsonError::UnexpectedByte { offset: cursor.pos });
    }
    Ok(guard.into_inner())
}

struct JsonCursor<'a> {
    src: &'a str,
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonCursor<'a> {
    #[inline]
    fn new(src: &'a str) -> Self {
        Self {
            src,
            bytes: src.as_bytes(),
            pos: 0,
        }
    }

    #[inline]
    fn is_eof(&self) -> bool {
        self.pos >= self.bytes.len()
    }

    #[inline]
    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    #[inline]
    fn skip_ws(&mut self) {
        while let Some(b) = self.peek() {
            if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn expect_byte(&mut self, expected: u8) -> Result<(), JsonError> {
        match self.peek() {
            Some(b) if b == expected => {
                self.pos += 1;
                Ok(())
            }
            Some(_) => Err(JsonError::UnexpectedByte { offset: self.pos }),
            None => Err(JsonError::UnexpectedEof { offset: self.pos }),
        }
    }

    fn check_depth(&self, depth: usize) -> Result<(), JsonError> {
        if depth > MAX_JSON_DEPTH {
            Err(JsonError::DepthExceeded { offset: self.pos })
        } else {
            Ok(())
        }
    }

    fn parse_openai_root(&mut self, depth: usize, ev: &mut TokenEvent) -> Result<(), JsonError> {
        self.check_depth(depth + 1)?;
        self.expect_byte(b'{')?;
        let mut saw_id_slot = false;
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(());
        }
        loop {
            self.skip_ws();
            let key = self.parse_string_cow()?;
            self.skip_ws();
            self.expect_byte(b':')?;
            self.skip_ws();
            if key.as_ref() == "choices" {
                self.parse_openai_choices(depth + 1, ev)?;
            } else if key.as_ref() == "id_slot" || key.as_ref() == "slot_id" {
                if saw_id_slot {
                    return Err(JsonError::UnexpectedByte { offset: self.pos });
                }
                saw_id_slot = true;
                ev.id_slot = self.parse_optional_i64()?;
            } else if key == "timings" {
                ev.timings = self.parse_optional_timings(depth + 1)?;
            } else {
                self.skip_value(depth + 1)?;
            }
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    break;
                }
                Some(_) => return Err(JsonError::UnexpectedByte { offset: self.pos }),
                None => return Err(JsonError::UnexpectedEof { offset: self.pos }),
            }
        }
        Ok(())
    }

    fn parse_openai_choices(&mut self, depth: usize, ev: &mut TokenEvent) -> Result<(), JsonError> {
        self.check_depth(depth + 1)?;
        self.expect_byte(b'[')?;
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(());
        }
        let mut idx = 0usize;
        loop {
            self.skip_ws();
            if idx == 0 && self.peek() == Some(b'{') {
                self.parse_openai_choice_obj(depth + 1, ev)?;
            } else {
                self.skip_value(depth + 1)?;
            }
            idx += 1;
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    break;
                }
                Some(_) => return Err(JsonError::UnexpectedByte { offset: self.pos }),
                None => return Err(JsonError::UnexpectedEof { offset: self.pos }),
            }
        }
        Ok(())
    }

    fn parse_openai_choice_obj(
        &mut self,
        depth: usize,
        ev: &mut TokenEvent,
    ) -> Result<(), JsonError> {
        self.check_depth(depth + 1)?;
        self.expect_byte(b'{')?;
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(());
        }
        loop {
            self.skip_ws();
            let key = self.parse_string_cow()?;
            self.skip_ws();
            self.expect_byte(b':')?;
            self.skip_ws();
            match key.as_ref() {
                "delta" => {
                    if self.peek() == Some(b'{') {
                        self.parse_openai_delta_obj(depth + 1, ev)?;
                    } else {
                        self.skip_value(depth + 1)?;
                    }
                }
                "finish_reason" => match self.peek() {
                    Some(b'n') => self.expect_literal(b"null")?,
                    Some(b'"') => {
                        let reason = self.parse_string_cow()?;
                        ev.finish_reason = Some(decode_finish_reason(reason.as_ref()));
                    }
                    Some(_) => return Err(JsonError::UnexpectedByte { offset: self.pos }),
                    None => return Err(JsonError::UnexpectedEof { offset: self.pos }),
                },
                "logprobs" => {
                    if self.peek() == Some(b'{') {
                        self.parse_openai_logprobs_obj(depth + 1, ev)?;
                    } else if self.peek() == Some(b'n') {
                        self.expect_literal(b"null")?;
                    } else {
                        self.skip_value(depth + 1)?;
                    }
                }
                _ => self.skip_value(depth + 1)?,
            }
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    break;
                }
                Some(_) => return Err(JsonError::UnexpectedByte { offset: self.pos }),
                None => return Err(JsonError::UnexpectedEof { offset: self.pos }),
            }
        }
        Ok(())
    }

    fn parse_openai_delta_obj(
        &mut self,
        depth: usize,
        ev: &mut TokenEvent,
    ) -> Result<(), JsonError> {
        self.check_depth(depth + 1)?;
        self.expect_byte(b'{')?;
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(());
        }
        loop {
            self.skip_ws();
            let key = self.parse_string_cow()?;
            self.skip_ws();
            self.expect_byte(b':')?;
            self.skip_ws();
            if key.as_ref() == "content" {
                match self.peek() {
                    Some(b'"') => {
                        self.parse_string_into(&mut ev.text)?;
                    }
                    Some(b'n') => self.expect_literal(b"null")?,
                    Some(_) => return Err(JsonError::UnexpectedByte { offset: self.pos }),
                    None => return Err(JsonError::UnexpectedEof { offset: self.pos }),
                }
            } else {
                self.skip_value(depth + 1)?;
            }
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    break;
                }
                Some(_) => return Err(JsonError::UnexpectedByte { offset: self.pos }),
                None => return Err(JsonError::UnexpectedEof { offset: self.pos }),
            }
        }
        Ok(())
    }

    fn parse_openai_logprobs_obj(
        &mut self,
        depth: usize,
        ev: &mut TokenEvent,
    ) -> Result<(), JsonError> {
        self.check_depth(depth + 1)?;
        self.expect_byte(b'{')?;
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(());
        }
        loop {
            self.skip_ws();
            let key = self.parse_string_cow()?;
            self.skip_ws();
            self.expect_byte(b':')?;
            self.skip_ws();
            if key.as_ref() == "content" && self.peek() == Some(b'[') {
                self.parse_openai_logprobs_content_array(depth + 1, ev)?;
            } else {
                self.skip_value(depth + 1)?;
            }
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    break;
                }
                Some(_) => return Err(JsonError::UnexpectedByte { offset: self.pos }),
                None => return Err(JsonError::UnexpectedEof { offset: self.pos }),
            }
        }
        Ok(())
    }

    fn parse_openai_logprobs_content_array(
        &mut self,
        depth: usize,
        ev: &mut TokenEvent,
    ) -> Result<(), JsonError> {
        self.check_depth(depth + 1)?;
        self.expect_byte(b'[')?;
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(());
        }
        let mut idx = 0usize;
        loop {
            self.skip_ws();
            if idx == 0 && self.peek() == Some(b'{') {
                self.parse_openai_logprob_item(depth + 1, ev)?;
            } else {
                self.skip_value(depth + 1)?;
            }
            idx += 1;
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    break;
                }
                Some(_) => return Err(JsonError::UnexpectedByte { offset: self.pos }),
                None => return Err(JsonError::UnexpectedEof { offset: self.pos }),
            }
        }
        Ok(())
    }

    fn parse_openai_logprob_item(
        &mut self,
        depth: usize,
        ev: &mut TokenEvent,
    ) -> Result<(), JsonError> {
        self.check_depth(depth + 1)?;
        self.expect_byte(b'{')?;
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(());
        }
        loop {
            self.skip_ws();
            let key = self.parse_string_cow()?;
            self.skip_ws();
            self.expect_byte(b':')?;
            self.skip_ws();
            match key.as_ref() {
                "logprob" => {
                    ev.logprob = Some(self.parse_number()?);
                }
                "top_logprobs" if self.peek() == Some(b'[') => {
                    self.parse_top_logprobs_array(depth + 1, ev)?;
                }
                _ => self.skip_value(depth + 1)?,
            }
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    break;
                }
                Some(_) => return Err(JsonError::UnexpectedByte { offset: self.pos }),
                None => return Err(JsonError::UnexpectedEof { offset: self.pos }),
            }
        }
        Ok(())
    }

    fn parse_top_logprobs_array(
        &mut self,
        depth: usize,
        ev: &mut TokenEvent,
    ) -> Result<(), JsonError> {
        self.check_depth(depth + 1)?;
        self.expect_byte(b'[')?;
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(());
        }
        loop {
            self.skip_ws();
            if self.peek() == Some(b'{') {
                self.parse_single_prob_entry(depth + 1, ev)?;
            } else {
                self.skip_value(depth + 1)?;
            }
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    break;
                }
                Some(_) => return Err(JsonError::UnexpectedByte { offset: self.pos }),
                None => return Err(JsonError::UnexpectedEof { offset: self.pos }),
            }
        }
        Ok(())
    }

    fn parse_single_prob_entry(
        &mut self,
        depth: usize,
        ev: &mut TokenEvent,
    ) -> Result<(), JsonError> {
        self.check_depth(depth + 1)?;
        self.expect_byte(b'{')?;
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(());
        }
        let mut lp: Option<f64> = None;
        let mut prob: Option<f64> = None;
        loop {
            self.skip_ws();
            let key = self.parse_string_cow()?;
            self.skip_ws();
            self.expect_byte(b':')?;
            self.skip_ws();
            if key.as_ref() == "logprob" {
                lp = Some(self.parse_number()?);
            } else if key.as_ref() == "prob" {
                prob = Some(self.parse_number()?);
            } else {
                self.skip_value(depth + 1)?;
            }
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    break;
                }
                Some(_) => return Err(JsonError::UnexpectedByte { offset: self.pos }),
                None => return Err(JsonError::UnexpectedEof { offset: self.pos }),
            }
        }
        let resolved = lp.or_else(|| prob.filter(|&p| p > 0.0 && p <= 1.0).map(f64::ln));
        if let Some(val) = resolved
            && val.is_finite()
            && ev.top_logprobs.len() < MAX_TOP_LOGPROBS
        {
            ev.top_logprobs.push(val);
            if ev.logprob.is_none() {
                ev.logprob = Some(val);
            }
        }
        Ok(())
    }

    fn parse_native_completion_root(
        &mut self,
        depth: usize,
        ev: &mut TokenEvent,
    ) -> Result<(), JsonError> {
        self.check_depth(depth + 1)?;
        self.expect_byte(b'{')?;
        let mut stop_flag = false;
        let mut stopped_limit = false;
        let mut stop_type_reason: Option<FinishReason> = None;
        let mut saw_id_slot = false;
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(());
        }
        loop {
            self.skip_ws();
            let key = self.parse_string_cow()?;
            self.skip_ws();
            self.expect_byte(b':')?;
            self.skip_ws();
            match key.as_ref() {
                "content" => match self.peek() {
                    Some(b'"') => {
                        self.parse_string_into(&mut ev.text)?;
                    }
                    Some(b'n') => self.expect_literal(b"null")?,
                    Some(_) => return Err(JsonError::UnexpectedByte { offset: self.pos }),
                    None => return Err(JsonError::UnexpectedEof { offset: self.pos }),
                },
                "stop" => {
                    stop_flag = self.parse_bool()?;
                }
                "stopped_limit" => {
                    stopped_limit = self.parse_bool()?;
                }
                "stop_type" => match self.peek() {
                    Some(b'n') => self.expect_literal(b"null")?,
                    Some(b'"') => {
                        let kind = self.parse_string_cow()?;
                        stop_type_reason = match kind.as_ref() {
                            "limit" => Some(FinishReason::Length),
                            "eos" | "word" => Some(FinishReason::Stop),
                            "none" | "" => None,
                            _ => Some(FinishReason::Other),
                        };
                    }
                    Some(_) => return Err(JsonError::UnexpectedByte { offset: self.pos }),
                    None => return Err(JsonError::UnexpectedEof { offset: self.pos }),
                },
                "id_slot" | "slot_id" => {
                    if saw_id_slot {
                        return Err(JsonError::UnexpectedByte { offset: self.pos });
                    }
                    saw_id_slot = true;
                    ev.id_slot = self.parse_optional_i64()?;
                }
                "timings" => {
                    ev.timings = self.parse_optional_timings(depth + 1)?;
                }
                "completion_probabilities" | "probabilities" if self.peek() == Some(b'[') => {
                    self.parse_native_probs_array(depth + 1, ev)?;
                }
                _ => self.skip_value(depth + 1)?,
            }
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    break;
                }
                Some(_) => return Err(JsonError::UnexpectedByte { offset: self.pos }),
                None => return Err(JsonError::UnexpectedEof { offset: self.pos }),
            }
        }
        if stop_flag {
            ev.finish_reason = Some(if stopped_limit {
                FinishReason::Length
            } else {
                stop_type_reason.unwrap_or(FinishReason::Stop)
            });
        }
        Ok(())
    }

    fn parse_optional_timings(&mut self, depth: usize) -> Result<Option<ServerTimings>, JsonError> {
        if self.peek() == Some(b'n') {
            self.expect_literal(b"null")?;
            return Ok(None);
        }
        self.check_depth(depth + 1)?;
        self.expect_byte(b'{')?;
        let mut timings = ServerTimings::default();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(Some(timings));
        }
        loop {
            self.skip_ws();
            let key = self.parse_string_cow()?;
            self.skip_ws();
            self.expect_byte(b':')?;
            self.skip_ws();
            match key.as_ref() {
                "prompt_ms" => {
                    timings.prompt_ms = Some(self.parse_non_negative_finite_f64()?);
                }
                "predicted_ms" => {
                    timings.predicted_ms = Some(self.parse_non_negative_finite_f64()?);
                }
                "predicted_per_token_ms" => {
                    timings.predicted_per_token_ms = Some(self.parse_non_negative_finite_f64()?);
                }
                "predicted_per_second" => {
                    timings.predicted_per_second = Some(self.parse_non_negative_finite_f64()?);
                }
                _ => self.skip_value(depth + 1)?,
            }
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    break;
                }
                Some(_) => return Err(JsonError::UnexpectedByte { offset: self.pos }),
                None => return Err(JsonError::UnexpectedEof { offset: self.pos }),
            }
        }
        Ok(Some(timings))
    }

    fn parse_non_negative_finite_f64(&mut self) -> Result<f64, JsonError> {
        let start = self.pos;
        let val = self.parse_number()?;
        if !val.is_finite() || val < 0.0 {
            return Err(JsonError::InvalidNumber { offset: start });
        }
        Ok(val)
    }

    fn parse_native_probs_array(
        &mut self,
        depth: usize,
        ev: &mut TokenEvent,
    ) -> Result<(), JsonError> {
        self.check_depth(depth + 1)?;
        self.expect_byte(b'[')?;
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(());
        }
        let mut idx = 0usize;
        loop {
            self.skip_ws();
            if idx == 0 && self.peek() == Some(b'{') {
                self.parse_native_prob_holder(depth + 1, ev)?;
            } else {
                self.skip_value(depth + 1)?;
            }
            idx += 1;
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    break;
                }
                Some(_) => return Err(JsonError::UnexpectedByte { offset: self.pos }),
                None => return Err(JsonError::UnexpectedEof { offset: self.pos }),
            }
        }
        Ok(())
    }

    fn parse_native_prob_holder(
        &mut self,
        depth: usize,
        ev: &mut TokenEvent,
    ) -> Result<(), JsonError> {
        self.check_depth(depth + 1)?;
        self.expect_byte(b'{')?;
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(());
        }
        loop {
            self.skip_ws();
            let key = self.parse_string_cow()?;
            self.skip_ws();
            self.expect_byte(b':')?;
            self.skip_ws();
            if (key.as_ref() == "probs" || key.as_ref() == "top_logprobs")
                && self.peek() == Some(b'[')
            {
                self.parse_top_logprobs_array(depth + 1, ev)?;
            } else if key.as_ref() == "logprob" {
                ev.logprob = Some(self.parse_number()?);
            } else {
                self.skip_value(depth + 1)?;
            }
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    break;
                }
                Some(_) => return Err(JsonError::UnexpectedByte { offset: self.pos }),
                None => return Err(JsonError::UnexpectedEof { offset: self.pos }),
            }
        }
        Ok(())
    }

    fn skip_value(&mut self, depth: usize) -> Result<(), JsonError> {
        self.skip_ws();
        match self.peek() {
            Some(b'{') => {
                self.check_depth(depth + 1)?;
                self.pos += 1;
                self.skip_ws();
                if self.peek() == Some(b'}') {
                    self.pos += 1;
                    return Ok(());
                }
                loop {
                    self.skip_ws();
                    self.skip_string()?;
                    self.skip_ws();
                    self.expect_byte(b':')?;
                    self.skip_value(depth + 1)?;
                    self.skip_ws();
                    match self.peek() {
                        Some(b',') => self.pos += 1,
                        Some(b'}') => {
                            self.pos += 1;
                            break;
                        }
                        Some(_) => return Err(JsonError::UnexpectedByte { offset: self.pos }),
                        None => return Err(JsonError::UnexpectedEof { offset: self.pos }),
                    }
                }
                Ok(())
            }
            Some(b'[') => {
                self.check_depth(depth + 1)?;
                self.pos += 1;
                self.skip_ws();
                if self.peek() == Some(b']') {
                    self.pos += 1;
                    return Ok(());
                }
                loop {
                    self.skip_value(depth + 1)?;
                    self.skip_ws();
                    match self.peek() {
                        Some(b',') => self.pos += 1,
                        Some(b']') => {
                            self.pos += 1;
                            break;
                        }
                        Some(_) => return Err(JsonError::UnexpectedByte { offset: self.pos }),
                        None => return Err(JsonError::UnexpectedEof { offset: self.pos }),
                    }
                }
                Ok(())
            }
            Some(b'"') => self.skip_string(),
            Some(b't') => self.expect_literal(b"true"),
            Some(b'f') => self.expect_literal(b"false"),
            Some(b'n') => self.expect_literal(b"null"),
            Some(b'-' | b'0'..=b'9') => {
                let _ = self.parse_number()?;
                Ok(())
            }
            Some(b'N' | b'I') => Err(JsonError::InvalidNumber { offset: self.pos }),
            Some(_) => Err(JsonError::UnexpectedByte { offset: self.pos }),
            None => Err(JsonError::UnexpectedEof { offset: self.pos }),
        }
    }

    fn parse_bool(&mut self) -> Result<bool, JsonError> {
        match self.peek() {
            Some(b't') => {
                self.expect_literal(b"true")?;
                Ok(true)
            }
            Some(b'f') => {
                self.expect_literal(b"false")?;
                Ok(false)
            }
            Some(_) => Err(JsonError::UnexpectedByte { offset: self.pos }),
            None => Err(JsonError::UnexpectedEof { offset: self.pos }),
        }
    }

    fn expect_literal(&mut self, lit: &[u8]) -> Result<(), JsonError> {
        if self.pos + lit.len() > self.bytes.len() {
            return Err(JsonError::UnexpectedEof { offset: self.pos });
        }
        if &self.bytes[self.pos..self.pos + lit.len()] != lit {
            return Err(JsonError::UnexpectedByte { offset: self.pos });
        }
        self.pos += lit.len();
        Ok(())
    }

    fn parse_string_cow(&mut self) -> Result<ScrubbedStr<'a>, JsonError> {
        self.expect_byte(b'"')?;
        let start = self.pos;
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                let slice = &self.src[start..self.pos];
                self.pos += 1;
                return Ok(ScrubbedStr::Borrowed(slice));
            }
            if b < 0x20 {
                return Err(JsonError::UnexpectedByte { offset: self.pos });
            }
            if b == b'\\' {
                let mut out = ScrubbedStr::Owned(String::with_capacity(self.pos - start + 16));
                if let ScrubbedStr::Owned(ref mut buf) = out {
                    push_str_scrubbing(buf, &self.src[start..self.pos]);
                    self.parse_string_tail_into(buf)?;
                }
                return Ok(out);
            }
            self.pos += 1;
        }
        Err(JsonError::UnexpectedEof { offset: self.pos })
    }

    fn parse_string_into(&mut self, out: &mut String) -> Result<(), JsonError> {
        self.expect_byte(b'"')?;
        let start = self.pos;
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                push_str_scrubbing(out, &self.src[start..self.pos]);
                self.pos += 1;
                return Ok(());
            }
            if b < 0x20 {
                return Err(JsonError::UnexpectedByte { offset: self.pos });
            }
            if b == b'\\' {
                push_str_scrubbing(out, &self.src[start..self.pos]);
                return self.parse_string_tail_into(out);
            }
            self.pos += 1;
        }
        Err(JsonError::UnexpectedEof { offset: self.pos })
    }

    fn parse_string_tail_into(&mut self, out: &mut String) -> Result<(), JsonError> {
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                self.pos += 1;
                return Ok(());
            }
            if b < 0x20 {
                return Err(JsonError::UnexpectedByte { offset: self.pos });
            }
            if b == b'\\' {
                let ch = self.decode_escape_char()?;
                let mut utf8_buf = [0u8; 4];
                push_str_scrubbing(out, ch.encode_utf8(&mut utf8_buf));
                continue;
            }
            let chunk_start = self.pos;
            while self.pos < self.bytes.len() {
                let c = self.bytes[self.pos];
                if c == b'"' || c == b'\\' || c < 0x20 {
                    break;
                }
                self.pos += 1;
            }
            push_str_scrubbing(out, &self.src[chunk_start..self.pos]);
        }
        Err(JsonError::UnexpectedEof { offset: self.pos })
    }

    fn skip_string(&mut self) -> Result<(), JsonError> {
        self.expect_byte(b'"')?;
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                self.pos += 1;
                return Ok(());
            }
            if b < 0x20 {
                return Err(JsonError::UnexpectedByte { offset: self.pos });
            }
            if b == b'\\' {
                let _ = self.decode_escape_char()?;
                continue;
            }
            self.pos += 1;
        }
        Err(JsonError::UnexpectedEof { offset: self.pos })
    }

    fn decode_escape_char(&mut self) -> Result<char, JsonError> {
        let esc_start = self.pos;
        self.pos += 1;
        let Some(esc) = self.peek() else {
            return Err(JsonError::UnexpectedEof { offset: self.pos });
        };
        self.pos += 1;
        match esc {
            b'"' => Ok('"'),
            b'\\' => Ok('\\'),
            b'/' => Ok('/'),
            b'b' => Ok('\x08'),
            b'f' => Ok('\x0C'),
            b'n' => Ok('\n'),
            b'r' => Ok('\r'),
            b't' => Ok('\t'),
            b'u' => {
                let code = self.parse_hex4(esc_start)?;
                if (0xD800..=0xDBFF).contains(&code) {
                    if self.pos + 2 > self.bytes.len()
                        || self.bytes[self.pos] != b'\\'
                        || self.bytes[self.pos + 1] != b'u'
                    {
                        return Err(JsonError::InvalidEscape { offset: esc_start });
                    }
                    self.pos += 2;
                    let low = self.parse_hex4(esc_start)?;
                    if !(0xDC00..=0xDFFF).contains(&low) {
                        return Err(JsonError::InvalidEscape { offset: esc_start });
                    }
                    let combined =
                        0x10000 + (((u32::from(code) - 0xD800) << 10) | (u32::from(low) - 0xDC00));
                    char::from_u32(combined).ok_or(JsonError::InvalidEscape { offset: esc_start })
                } else if (0xDC00..=0xDFFF).contains(&code) {
                    Err(JsonError::InvalidEscape { offset: esc_start })
                } else {
                    char::from_u32(u32::from(code))
                        .ok_or(JsonError::InvalidEscape { offset: esc_start })
                }
            }
            _ => Err(JsonError::InvalidEscape { offset: esc_start }),
        }
    }

    fn parse_hex4(&mut self, err_offset: usize) -> Result<u16, JsonError> {
        if self.pos + 4 > self.bytes.len() {
            return Err(JsonError::InvalidEscape { offset: err_offset });
        }
        let mut val = 0u16;
        for _ in 0..4 {
            let d = match self.bytes[self.pos] {
                b'0'..=b'9' => u16::from(self.bytes[self.pos] - b'0'),
                b'a'..=b'f' => u16::from(self.bytes[self.pos] - b'a' + 10),
                b'A'..=b'F' => u16::from(self.bytes[self.pos] - b'A' + 10),
                _ => return Err(JsonError::InvalidEscape { offset: err_offset }),
            };
            val = (val << 4) | d;
            self.pos += 1;
        }
        Ok(val)
    }

    fn parse_number(&mut self) -> Result<f64, JsonError> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        match self.peek() {
            Some(b'0') => {
                self.pos += 1;
                if matches!(self.peek(), Some(b'0'..=b'9')) {
                    return Err(JsonError::InvalidNumber { offset: start });
                }
            }
            Some(b'1'..=b'9') => {
                self.pos += 1;
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => return Err(JsonError::InvalidNumber { offset: start }),
        }
        if self.peek() == Some(b'.') {
            self.pos += 1;
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(JsonError::InvalidNumber { offset: start });
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(JsonError::InvalidNumber { offset: start });
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        let slice = &self.src[start..self.pos];
        let parsed = slice
            .parse::<f64>()
            .map_err(|_| JsonError::InvalidNumber { offset: start })?;
        if !parsed.is_finite() {
            return Err(JsonError::InvalidNumber { offset: start });
        }
        Ok(parsed)
    }

    fn parse_optional_i64(&mut self) -> Result<Option<i64>, JsonError> {
        if self.peek() == Some(b'n') {
            self.expect_literal(b"null")?;
            return Ok(None);
        }
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        match self.peek() {
            Some(b'0') => {
                self.pos += 1;
                if matches!(self.peek(), Some(b'0'..=b'9')) {
                    return Err(JsonError::InvalidNumber { offset: start });
                }
            }
            Some(b'1'..=b'9') => {
                self.pos += 1;
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => return Err(JsonError::InvalidNumber { offset: start }),
        }
        if matches!(self.peek(), Some(b'.' | b'e' | b'E')) {
            return Err(JsonError::InvalidNumber { offset: start });
        }
        let slice = &self.src[start..self.pos];
        let parsed = slice
            .parse::<i64>()
            .map_err(|_| JsonError::InvalidNumber { offset: start })?;
        Ok(Some(parsed))
    }
}

fn decode_finish_reason(raw: &str) -> FinishReason {
    match raw {
        "stop" => FinishReason::Stop,
        "length" => FinishReason::Length,
        "content_filter" => FinishReason::ContentFilter,
        "tool_calls" => FinishReason::ToolCalls,
        _ => FinishReason::Other,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_both_dialects_surrogate_pairs_and_rejects_malformed_json() {
        let openai = concat!(
            r#"{"choices":[{"delta":{"content":"Hi \uD83D\uDE00"},"finish_reason":null,"#,
            r#""logprobs":{"content":[{"logprob":-0.12,"top_logprobs":[{"logprob":-0.12},"#,
            r#"{"logprob":-2.5}]}]}}]}"#,
        )
        .as_bytes();
        let ev =
            parse_sse_json_event(WireDialect::OpenAiChatCompletions, openai).expect("openai parse");
        assert_eq!(ev.text, "Hi \u{1F600}");
        assert_eq!(ev.finish_reason, None);
        assert_eq!(ev.logprob, Some(-0.12));
        assert_eq!(ev.top_logprobs, vec![-0.12, -2.5]);

        let native = concat!(
            r#"{"content":"ok","stop":true,"stopped_limit":true,"#,
            r#""completion_probabilities":[{"probs":[{"logprob":-0.3},{"logprob":-1.8}]}]}"#,
        )
        .as_bytes();
        let ev2 =
            parse_sse_json_event(WireDialect::NativeCompletion, native).expect("native parse");
        assert_eq!(ev2.text, "ok");
        assert_eq!(ev2.finish_reason, Some(FinishReason::Length));
        assert_eq!(ev2.top_logprobs, vec![-0.3, -1.8]);

        assert!(matches!(
            parse_sse_json_event(WireDialect::NativeCompletion, br#"{"content":"\uD83D"}"#),
            Err(JsonError::InvalidEscape { .. })
        ));

        // Escaped object keys exercise the RAII drop-scrubbing Owned branch of `ScrubbedStr`,
        // while plain keys remain strictly Borrowed (0 heap allocation).
        let mut plain_cur = JsonCursor::new(r#""choices""#);
        let plain_key = plain_cur.parse_string_cow().expect("plain key");
        assert!(matches!(plain_key, ScrubbedStr::Borrowed("choices")));

        let mut esc_cur = JsonCursor::new(r#""ch\u006fices""#);
        let esc_key = esc_cur.parse_string_cow().expect("escaped key");
        assert!(matches!(esc_key, ScrubbedStr::Owned(_)));
        assert_eq!(esc_key.as_ref(), "choices");

        let ev3 = parse_sse_json_event(
            WireDialect::OpenAiChatCompletions,
            br#"{"ch\u006fices":[{"delta":{"con\u0074ent":"secret-esc"},"finish_reason":"st\u006fp"}]}"#,
        )
        .expect("escaped keys parse");
        assert_eq!(ev3.text, "secret-esc");
        assert_eq!(ev3.finish_reason, Some(FinishReason::Stop));
        assert!(matches!(
            parse_sse_json_event(WireDialect::NativeCompletion, br#"{"content":"\uDE00"}"#),
            Err(JsonError::InvalidEscape { .. })
        ));
        assert!(matches!(
            parse_sse_json_event(WireDialect::NativeCompletion, br#"{"x":NaN}"#),
            Err(JsonError::InvalidNumber { .. })
        ));
        assert!(matches!(
            parse_sse_json_event(WireDialect::NativeCompletion, br#"{"x":Infinity}"#),
            Err(JsonError::InvalidNumber { .. })
        ));
        assert!(matches!(
            parse_sse_json_event(WireDialect::NativeCompletion, &[0x7B, 0xFF, 0x7D]),
            Err(JsonError::InvalidUtf8 { .. })
        ));

        let mut deep = String::new();
        for _ in 0..35 {
            deep.push_str("{\"a\":");
        }
        deep.push('1');
        for _ in 0..35 {
            deep.push('}');
        }
        assert!(matches!(
            parse_sse_json_event(WireDialect::NativeCompletion, deep.as_bytes()),
            Err(JsonError::DepthExceeded { .. })
        ));
    }
}
