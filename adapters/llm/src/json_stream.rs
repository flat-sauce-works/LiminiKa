// name: adapters/llm/src/json_stream.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Zero-DOM RFC 8259 streaming JSON extractor for native `/completion` and OpenAI
//! `/v1/chat/completions` SSE chunks (`0 std::net`, `0 unsafe`, `0` external deps, WASM).
//!
//! Extracts [`TokenEvent`] directly in a single recursive-descent pass without constructing an
//! intermediate JSON DOM tree, while enforcing:
//! - Hard nesting depth ceiling (`MAX_JSON_DEPTH = 32`),
//! - Bounded top-K logprob and candidate-token retention (`<= MAX_TOP_LOGPROBS`,
//!   `<= MAX_CANDIDATE_TOKEN_BYTES` per candidate token string) with full-capacity zero-scrubbing,
//! - Strict RFC 8259 number lexing plus `is_finite()` validation (rejects `NaN` / `Infinity`),
//! - Full `\uXXXX` UTF-16 surrogate-pair decoding and fail-closed rejection of lone surrogates.

use crate::confinement::{push_str_scrubbing, scrub_string_capacity};
use crate::json_event::{
    decode_finish_reason, merge_subtoken_probs, normalize_neg_zero, prob_to_logprob,
};
use crate::wire_error::{JsonError, WireDialect};

pub use crate::json_event::{
    CandidateToken, FinishReason, MAX_CANDIDATE_TOKEN_BYTES, MAX_JSON_DEPTH, MAX_TOP_LOGPROBS,
    ServerTimings, TokenEvent,
};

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

impl Drop for ScrubbedStr<'_> {
    fn drop(&mut self) {
        if let Self::Owned(s) = self {
            scrub_string_capacity(s);
        }
    }
}

/// Safe RAII guard scrubbing a temporary owned string across its full heap capacity on [`Drop`].
struct ScrubLocalString(String);

impl ScrubLocalString {
    #[inline]
    fn new() -> Self {
        Self(String::new())
    }

    #[inline]
    fn take(&mut self) -> String {
        core::mem::take(&mut self.0)
    }

    #[inline]
    fn scrub_and_clear(&mut self) {
        scrub_string_capacity(&mut self.0);
    }
}

impl Drop for ScrubLocalString {
    fn drop(&mut self) {
        scrub_string_capacity(&mut self.0);
    }
}

/// Parses one SSE JSON data payload directly into a normalized [`TokenEvent`] for `dialect`.
pub fn parse_sse_json_event(dialect: WireDialect, payload: &[u8]) -> Result<TokenEvent, JsonError> {
    let text = core::str::from_utf8(payload).map_err(|e| JsonError::InvalidUtf8 {
        offset: e.valid_up_to(),
    })?;
    let mut cursor = JsonCursor::new(text);
    let mut ev = TokenEvent::default();
    cursor.skip_ws();
    match dialect {
        WireDialect::OpenAiChatCompletions | WireDialect::OpenAiChatCompletionsStandard => {
            cursor.parse_openai_root(0, &mut ev)?
        }
        WireDialect::NativeCompletion => cursor.parse_native_completion_root(0, &mut ev)?,
    }
    cursor.skip_ws();
    if !cursor.is_eof() {
        return Err(JsonError::UnexpectedByte { offset: cursor.pos });
    }
    Ok(ev)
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

    fn parse_object<F>(&mut self, depth: usize, mut on_member: F) -> Result<(), JsonError>
    where
        F: FnMut(&mut Self, &str) -> Result<(), JsonError>,
    {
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
            on_member(self, key.as_ref())?;
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(());
                }
                Some(_) => return Err(JsonError::UnexpectedByte { offset: self.pos }),
                None => return Err(JsonError::UnexpectedEof { offset: self.pos }),
            }
        }
    }

    fn parse_array<F>(&mut self, depth: usize, mut on_elem: F) -> Result<(), JsonError>
    where
        F: FnMut(&mut Self, usize) -> Result<(), JsonError>,
    {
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
            on_elem(self, idx)?;
            idx += 1;
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(());
                }
                Some(_) => return Err(JsonError::UnexpectedByte { offset: self.pos }),
                None => return Err(JsonError::UnexpectedEof { offset: self.pos }),
            }
        }
    }

    fn parse_nullable_string_into(&mut self, out: &mut String) -> Result<(), JsonError> {
        match self.peek() {
            Some(b'"') => self.parse_string_into(out),
            Some(b'n') => self.expect_literal(b"null"),
            Some(_) => Err(JsonError::UnexpectedByte { offset: self.pos }),
            None => Err(JsonError::UnexpectedEof { offset: self.pos }),
        }
    }

    fn parse_openai_root(&mut self, depth: usize, ev: &mut TokenEvent) -> Result<(), JsonError> {
        let mut saw_id_slot = false;
        let mut root_truncated: Option<bool> = None;
        self.parse_object(depth, |cur, key| match key {
            "choices" => cur.parse_array(depth + 1, |c, idx| {
                if idx == 0 && c.peek() == Some(b'{') {
                    c.parse_openai_choice_obj(depth + 2, ev)
                } else {
                    c.skip_value(depth + 2)
                }
            }),
            "id_slot" | "slot_id" => {
                if saw_id_slot {
                    return Err(JsonError::UnexpectedByte { offset: cur.pos });
                }
                saw_id_slot = true;
                ev.id_slot = cur.parse_optional_i64()?;
                Ok(())
            }
            "truncated" => {
                root_truncated = cur.parse_optional_bool()?;
                Ok(())
            }
            "timings" => {
                ev.timings = cur.parse_optional_timings(depth + 1)?;
                Ok(())
            }
            _ => cur.skip_value(depth + 1),
        })?;
        if root_truncated.is_some() {
            let mut t = ev.timings.unwrap_or_default();
            if t.truncated.is_none() {
                t.truncated = root_truncated;
            }
            ev.timings = Some(t);
        }
        Ok(())
    }

    fn parse_openai_choice_obj(
        &mut self,
        depth: usize,
        ev: &mut TokenEvent,
    ) -> Result<(), JsonError> {
        self.parse_object(depth, |cur, key| match key {
            "delta" if cur.peek() == Some(b'{') => cur.parse_object(depth + 1, |c, dk| {
                if dk == "content" {
                    c.parse_nullable_string_into(&mut ev.text)
                } else {
                    c.skip_value(depth + 2)
                }
            }),
            "finish_reason" => match cur.peek() {
                Some(b'n') => cur.expect_literal(b"null"),
                Some(b'"') => {
                    let reason = cur.parse_string_cow()?;
                    ev.finish_reason = Some(decode_finish_reason(reason.as_ref()));
                    Ok(())
                }
                Some(_) => Err(JsonError::UnexpectedByte { offset: cur.pos }),
                None => Err(JsonError::UnexpectedEof { offset: cur.pos }),
            },
            "logprobs" if cur.peek() == Some(b'{') => cur.parse_object(depth + 1, |c, lk| {
                if lk == "content" && c.peek() == Some(b'[') {
                    c.parse_array(depth + 2, |ac, idx| {
                        if ac.peek() == Some(b'{') {
                            if idx == 0 {
                                ac.parse_openai_logprob_item(depth + 3, ev)
                            } else {
                                let mut sub = TokenEvent::default();
                                ac.parse_openai_logprob_item(depth + 3, &mut sub)?;
                                merge_subtoken_probs(ev, &mut sub);
                                Ok(())
                            }
                        } else {
                            ac.skip_value(depth + 3)
                        }
                    })
                } else {
                    c.skip_value(depth + 2)
                }
            }),
            "logprobs" if cur.peek() == Some(b'n') => cur.expect_literal(b"null"),
            _ => cur.skip_value(depth + 1),
        })
    }

    fn parse_openai_logprob_item(
        &mut self,
        depth: usize,
        ev: &mut TokenEvent,
    ) -> Result<(), JsonError> {
        self.parse_object(depth, |cur, key| match key {
            "logprob" => {
                if let Some(v) = cur.parse_optional_number()? {
                    ev.logprob = Some(v);
                }
                Ok(())
            }
            "top_logprobs" if cur.peek() == Some(b'[') => {
                cur.parse_top_logprobs_array(depth + 1, ev)
            }
            "top_logprobs" if cur.peek() == Some(b'n') => cur.expect_literal(b"null"),
            _ => cur.skip_value(depth + 1),
        })
    }

    fn parse_top_logprobs_array(
        &mut self,
        depth: usize,
        ev: &mut TokenEvent,
    ) -> Result<(), JsonError> {
        self.parse_array(depth, |cur, _| {
            if cur.peek() == Some(b'{') {
                cur.parse_single_prob_entry(depth + 1, ev)
            } else {
                cur.skip_value(depth + 1)
            }
        })
    }

    fn parse_single_prob_entry(
        &mut self,
        depth: usize,
        ev: &mut TokenEvent,
    ) -> Result<(), JsonError> {
        let mut lp: Option<f64> = None;
        let mut prob: Option<f64> = None;
        let mut tok_guard = ScrubLocalString::new();
        let mut saw_tok = false;
        let retain_candidate = ev.top_logprobs.len() < MAX_TOP_LOGPROBS;

        self.parse_object(depth, |cur, key| match key {
            "logprob" => {
                lp = cur.parse_optional_number()?;
                Ok(())
            }
            "prob" => {
                prob = cur.parse_optional_number()?;
                Ok(())
            }
            "token" | "tok_str" | "content" => match cur.peek() {
                Some(b'"') => {
                    if retain_candidate {
                        tok_guard.scrub_and_clear();
                        cur.parse_bounded_string_into(&mut tok_guard.0, MAX_CANDIDATE_TOKEN_BYTES)?;
                        saw_tok = true;
                        Ok(())
                    } else {
                        cur.skip_string()
                    }
                }
                Some(b'n') => cur.expect_literal(b"null"),
                Some(_) => Err(JsonError::UnexpectedByte { offset: cur.pos }),
                None => Err(JsonError::UnexpectedEof { offset: cur.pos }),
            },
            _ => cur.skip_value(depth + 1),
        })?;

        let resolved = lp.or_else(|| prob.and_then(prob_to_logprob));
        if let Some(val) = resolved
            && val.is_finite()
            && ev.top_logprobs.len() < MAX_TOP_LOGPROBS
        {
            ev.top_logprobs.push(val);
            if saw_tok {
                ev.top_candidates.push(CandidateToken {
                    token: tok_guard.take(),
                    logprob: val,
                });
            }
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
        let mut stop_flag = false;
        let mut stopped_limit = false;
        let mut stop_type_reason: Option<FinishReason> = None;
        let mut saw_id_slot = false;
        let mut root_tokens_cached: Option<u32> = None;
        let mut root_tokens_evaluated: Option<u32> = None;
        let mut root_tokens_predicted: Option<u32> = None;
        let mut root_truncated: Option<bool> = None;

        self.parse_object(depth, |cur, key| match key {
            "content" => cur.parse_nullable_string_into(&mut ev.text),
            "stop" => {
                stop_flag = cur.parse_optional_bool()?.unwrap_or(false);
                Ok(())
            }
            "stopped_limit" => {
                stopped_limit = cur.parse_optional_bool()?.unwrap_or(false);
                Ok(())
            }
            "truncated" => {
                root_truncated = cur.parse_optional_bool()?;
                Ok(())
            }
            "tokens_cached" => {
                root_tokens_cached = cur.parse_optional_u32()?;
                Ok(())
            }
            "tokens_evaluated" => {
                root_tokens_evaluated = cur.parse_optional_u32()?;
                Ok(())
            }
            "tokens_predicted" => {
                root_tokens_predicted = cur.parse_optional_u32()?;
                Ok(())
            }
            "stop_type" => match cur.peek() {
                Some(b'n') => cur.expect_literal(b"null"),
                Some(b'"') => {
                    let kind = cur.parse_string_cow()?;
                    stop_type_reason = match kind.as_ref() {
                        "limit" => Some(FinishReason::Length),
                        "eos" | "word" => Some(FinishReason::Stop),
                        "none" | "" => None,
                        _ => Some(FinishReason::Other),
                    };
                    Ok(())
                }
                Some(_) => Err(JsonError::UnexpectedByte { offset: cur.pos }),
                None => Err(JsonError::UnexpectedEof { offset: cur.pos }),
            },
            "id_slot" | "slot_id" => {
                if saw_id_slot {
                    return Err(JsonError::UnexpectedByte { offset: cur.pos });
                }
                saw_id_slot = true;
                ev.id_slot = cur.parse_optional_i64()?;
                Ok(())
            }
            "timings" => {
                ev.timings = cur.parse_optional_timings(depth + 1)?;
                Ok(())
            }
            "completion_probabilities" | "probabilities" if cur.peek() == Some(b'[') => cur
                .parse_array(depth + 1, |c, idx| {
                    if c.peek() == Some(b'{') {
                        if idx == 0 {
                            c.parse_native_prob_holder(depth + 2, ev)
                        } else {
                            let mut sub = TokenEvent::default();
                            c.parse_native_prob_holder(depth + 2, &mut sub)?;
                            merge_subtoken_probs(ev, &mut sub);
                            Ok(())
                        }
                    } else {
                        c.skip_value(depth + 2)
                    }
                }),
            "completion_probabilities" | "probabilities" if cur.peek() == Some(b'n') => {
                cur.expect_literal(b"null")
            }
            _ => cur.skip_value(depth + 1),
        })?;

        if root_tokens_cached.is_some()
            || root_tokens_evaluated.is_some()
            || root_tokens_predicted.is_some()
            || root_truncated.is_some()
        {
            let mut t = ev.timings.unwrap_or_default();
            if t.tokens_cached.is_none() {
                t.tokens_cached = root_tokens_cached;
            }
            if t.tokens_evaluated.is_none() {
                t.tokens_evaluated = root_tokens_evaluated;
            }
            if t.tokens_predicted.is_none() {
                t.tokens_predicted = root_tokens_predicted;
            }
            if t.truncated.is_none() {
                t.truncated = root_truncated;
            }
            ev.timings = Some(t);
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
        let mut timings = ServerTimings::default();
        self.parse_object(depth, |cur, key| match key {
            "prompt_ms" => {
                timings.prompt_ms = cur.parse_optional_non_negative_finite_f64()?;
                Ok(())
            }
            "predicted_ms" => {
                timings.predicted_ms = cur.parse_optional_non_negative_finite_f64()?;
                Ok(())
            }
            "predicted_per_token_ms" => {
                timings.predicted_per_token_ms = cur.parse_optional_non_negative_finite_f64()?;
                Ok(())
            }
            "predicted_per_second" => {
                timings.predicted_per_second = cur.parse_optional_non_negative_finite_f64()?;
                Ok(())
            }
            "cache_n" | "tokens_cached" => {
                timings.tokens_cached = cur.parse_optional_u32()?;
                Ok(())
            }
            "prompt_n" | "tokens_evaluated" => {
                timings.tokens_evaluated = cur.parse_optional_u32()?;
                Ok(())
            }
            "predicted_n" | "tokens_predicted" => {
                timings.tokens_predicted = cur.parse_optional_u32()?;
                Ok(())
            }
            "truncated" => {
                timings.truncated = cur.parse_optional_bool()?;
                Ok(())
            }
            _ => cur.skip_value(depth + 1),
        })?;
        Ok(Some(timings))
    }

    fn parse_optional_non_negative_finite_f64(&mut self) -> Result<Option<f64>, JsonError> {
        if self.peek() == Some(b'n') {
            self.expect_literal(b"null")?;
            return Ok(None);
        }
        let start = self.pos;
        let val = self.parse_number()?;
        if !val.is_finite() || val < 0.0 {
            return Err(JsonError::InvalidNumber { offset: start });
        }
        Ok(Some(normalize_neg_zero(val)))
    }

    fn parse_optional_number(&mut self) -> Result<Option<f64>, JsonError> {
        if self.peek() == Some(b'n') {
            self.expect_literal(b"null")?;
            return Ok(None);
        }
        Ok(Some(normalize_neg_zero(self.parse_number()?)))
    }

    fn parse_optional_bool(&mut self) -> Result<Option<bool>, JsonError> {
        if self.peek() == Some(b'n') {
            self.expect_literal(b"null")?;
            return Ok(None);
        }
        Ok(Some(self.parse_bool()?))
    }

    fn parse_optional_u32(&mut self) -> Result<Option<u32>, JsonError> {
        let start = self.pos;
        let Some(raw) = self.parse_optional_i64()? else {
            return Ok(None);
        };
        let val = u32::try_from(raw).map_err(|_| JsonError::InvalidNumber { offset: start })?;
        Ok(Some(val))
    }

    fn parse_native_prob_holder(
        &mut self,
        depth: usize,
        ev: &mut TokenEvent,
    ) -> Result<(), JsonError> {
        let mut holder_lp: Option<f64> = None;
        let mut holder_prob: Option<f64> = None;
        self.parse_object(depth, |cur, key| match key {
            "probs" | "top_logprobs" | "top_probs" if cur.peek() == Some(b'[') => {
                cur.parse_top_logprobs_array(depth + 1, ev)
            }
            "probs" | "top_logprobs" | "top_probs" if cur.peek() == Some(b'n') => {
                cur.expect_literal(b"null")
            }
            "logprob" => {
                holder_lp = cur.parse_optional_number()?;
                Ok(())
            }
            "prob" => {
                holder_prob = cur.parse_optional_number()?;
                Ok(())
            }
            _ => cur.skip_value(depth + 1),
        })?;
        if let Some(lp) = holder_lp.or_else(|| holder_prob.and_then(prob_to_logprob)) {
            ev.logprob = Some(lp);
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
                            return Ok(());
                        }
                        Some(_) => return Err(JsonError::UnexpectedByte { offset: self.pos }),
                        None => return Err(JsonError::UnexpectedEof { offset: self.pos }),
                    }
                }
            }
            Some(b'[') => self.parse_array(depth, |cur, _| cur.skip_value(depth + 1)),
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
                    let mut truncated = false;
                    self.parse_string_tail_into(buf, usize::MAX, &mut truncated)?;
                }
                return Ok(out);
            }
            self.pos += 1;
        }
        Err(JsonError::UnexpectedEof { offset: self.pos })
    }

    fn parse_string_into(&mut self, out: &mut String) -> Result<(), JsonError> {
        self.parse_bounded_string_into(out, usize::MAX)
    }

    /// Decodes a full RFC 8259 JSON string, validating all escapes/surrogates to the closing
    /// quote while retaining at most `max_bytes` UTF-8 bytes in `out` (latching `truncated` once
    /// a multi-byte char cannot fit so subsequent ASCII chars never splice past the truncation
    /// boundary).
    fn parse_bounded_string_into(
        &mut self,
        out: &mut String,
        max_bytes: usize,
    ) -> Result<(), JsonError> {
        self.expect_byte(b'"')?;
        let start = self.pos;
        let mut truncated = false;
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                push_bounded_utf8(out, &self.src[start..self.pos], max_bytes, &mut truncated);
                self.pos += 1;
                return Ok(());
            }
            if b < 0x20 {
                return Err(JsonError::UnexpectedByte { offset: self.pos });
            }
            if b == b'\\' {
                push_bounded_utf8(out, &self.src[start..self.pos], max_bytes, &mut truncated);
                return self.parse_string_tail_into(out, max_bytes, &mut truncated);
            }
            self.pos += 1;
        }
        Err(JsonError::UnexpectedEof { offset: self.pos })
    }

    fn parse_string_tail_into(
        &mut self,
        out: &mut String,
        max_bytes: usize,
        truncated: &mut bool,
    ) -> Result<(), JsonError> {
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
                push_bounded_utf8(out, ch.encode_utf8(&mut utf8_buf), max_bytes, truncated);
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
            push_bounded_utf8(out, &self.src[chunk_start..self.pos], max_bytes, truncated);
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

fn push_bounded_utf8(out: &mut String, chunk: &str, max_bytes: usize, truncated: &mut bool) {
    if chunk.is_empty() || *truncated || out.len() >= max_bytes {
        if !chunk.is_empty() {
            *truncated = true;
        }
        return;
    }
    let remaining = max_bytes - out.len();
    if chunk.len() <= remaining {
        push_str_scrubbing(out, chunk);
        return;
    }
    let mut end = remaining;
    while end > 0 && !chunk.is_char_boundary(end) {
        end -= 1;
    }
    if end > 0 {
        push_str_scrubbing(out, &chunk[..end]);
    }
    *truncated = true;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_both_dialects_surrogate_pairs_and_rejects_malformed_json() {
        let openai = concat!(
            r#"{"choices":[{"delta":{"content":"Hi \uD83D\uDE00"},"finish_reason":null,"#,
            r#""logprobs":{"content":[{"logprob":-0.12,"top_logprobs":[{"token":"Hi","logprob":-0.12},"#,
            r#"{"token":"Yo","logprob":-2.5}]}]}}]}"#,
        )
        .as_bytes();
        let ev =
            parse_sse_json_event(WireDialect::OpenAiChatCompletions, openai).expect("openai parse");
        assert_eq!(ev.text, "Hi \u{1F600}");
        assert_eq!(ev.finish_reason, None);
        assert_eq!(ev.logprob, Some(-0.12));
        assert_eq!(ev.top_logprobs, vec![-0.12, -2.5]);
        assert_eq!(ev.top_candidates.len(), 2);
        assert_eq!(ev.top_candidates[0].token, "Hi");
        assert_eq!(ev.top_candidates[1].token, "Yo");

        let native = concat!(
            r#"{"content":"ok","stop":true,"stopped_limit":true,"#,
            r#""completion_probabilities":[{"probs":[{"tok_str":"ok","logprob":-0.3},"#,
            r#"{"tok_str":"no","logprob":-1.8}]}]}"#,
        )
        .as_bytes();
        let ev2 =
            parse_sse_json_event(WireDialect::NativeCompletion, native).expect("native parse");
        assert_eq!(ev2.text, "ok");
        assert_eq!(ev2.finish_reason, Some(FinishReason::Length));
        assert_eq!(ev2.top_logprobs, vec![-0.3, -1.8]);
        assert_eq!(ev2.top_candidates.len(), 2);
        assert_eq!(ev2.top_candidates[0].token, "ok");
        assert_eq!(ev2.top_candidates[1].token, "no");

        assert!(matches!(
            parse_sse_json_event(WireDialect::NativeCompletion, br#"{"content":"\uD83D"}"#),
            Err(JsonError::InvalidEscape { .. })
        ));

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

    #[test]
    fn candidate_tokens_enforce_bounds_validate_tail_and_scrub_full_capacity() {
        let long_tok = "\u{6771}".repeat(40); // 120 UTF-8 bytes > MAX_CANDIDATE_TOKEN_BYTES (64)
        let mut entries = String::new();
        for idx in 0..(MAX_TOP_LOGPROBS + 5) {
            if idx > 0 {
                entries.push(',');
            }
            if idx == 0 {
                entries.push_str(&format!(r#"{{"tok_str":"{long_tok}","logprob":-0.1}}"#));
            } else {
                entries.push_str(&format!(r#"{{"token":"c{idx}","logprob":-1.{idx}}}"#));
            }
        }
        let payload = format!(
            r#"{{"content":"x","stop":false,"completion_probabilities":[{{"probs":[{entries}]}}]}}"#
        );
        let mut ev = parse_sse_json_event(WireDialect::NativeCompletion, payload.as_bytes())
            .expect("bounded parse");
        assert_eq!(ev.top_logprobs.len(), MAX_TOP_LOGPROBS);
        assert_eq!(ev.top_candidates.len(), MAX_TOP_LOGPROBS);
        assert!(ev.top_candidates[0].token.len() <= MAX_CANDIDATE_TOKEN_BYTES);
        assert_eq!(ev.top_candidates[0].token.len(), 63); // 21 x 3-byte UTF-8 chars, no split
        assert_eq!(ev.top_candidates[1].token, "c1");

        // Invalid escape AFTER the 64-byte truncation point must still fail closed.
        let bad_tail = format!(
            r#"{{"content":"x","completion_probabilities":[{{"probs":[{{"tok_str":"{}\uD83D","logprob":-0.2}}]}}]}}"#,
            "a".repeat(80)
        );
        assert!(matches!(
            parse_sse_json_event(WireDialect::NativeCompletion, bad_tail.as_bytes()),
            Err(JsonError::InvalidEscape { .. })
        ));

        // Full-capacity scrub clears text, logprobs, and every candidate token.
        ev.scrub();
        assert!(ev.text.is_empty());
        assert!(ev.top_logprobs.is_empty());
        assert!(ev.top_candidates.is_empty());
        assert_eq!(ev.logprob, None);
    }

    #[test]
    fn real_llama_server_null_timings_post_sampling_probs_multi_subtoken_and_utf8_splice_guard() {
        // Null timings fields, -0.0 normalization, tokens_cached/predicted,
        // truncated flag, null logprob, and post_sampling_probs top_probs + prob > 1.0 tolerance.
        let golden = concat!(
            r#"{"content":"\u6771","stop":true,"id_slot":0,"truncated":false,"#,
            r#""tokens_cached":24,"tokens_evaluated":17,"tokens_predicted":5,"#,
            r#""timings":{"prompt_ms":null,"predicted_ms":18.5,"predicted_per_token_ms":null,"#,
            r#""predicted_per_second":-0.0,"cache_n":24,"prompt_n":17,"predicted_n":5},"#,
            r#""completion_probabilities":[{"content":"\u6771","prob":1.0000001,"logprob":null,"#,
            r#""top_probs":[{"content":"\u6771","prob":1.0000001},{"content":"\u897F","prob":0.25}]}, "#,
            r#"{"content":"","logprob":-0.5,"top_logprobs":[{"token":"b1","logprob":-0.70},"#,
            r#"{"token":"b2","logprob":-0.72}]}]}"#,
        );
        let ev = parse_sse_json_event(WireDialect::NativeCompletion, golden.as_bytes())
            .expect("real llama-server golden chunk");
        assert_eq!(ev.text, "\u{6771}");
        assert_eq!(ev.id_slot, Some(0));
        let t = ev.timings.expect("timings present");
        assert_eq!(t.prompt_ms, None);
        assert_eq!(t.predicted_ms, Some(18.5));
        assert_eq!(t.predicted_per_token_ms, None);
        assert_eq!(t.predicted_per_second, Some(0.0));
        assert!(t.predicted_per_second.unwrap().is_sign_positive());
        assert_eq!(t.tokens_cached, Some(24));
        assert_eq!(t.tokens_evaluated, Some(17));
        assert_eq!(t.tokens_predicted, Some(5));
        assert_eq!(t.truncated, Some(false));

        // OpenAI timings with `prompt_n` + `cache_n` + `predicted_n` + root `truncated` and native fallback.
        let oai_timings = concat!(
            r#"{"choices":[{"index":0,"delta":{},"finish_reason":"stop"}],"truncated":true,"#,
            r#""timings":{"cache_n":147,"prompt_n":15,"prompt_ms":13.3,"predicted_n":23}}"#,
        );
        let oai_t_ev =
            parse_sse_json_event(WireDialect::OpenAiChatCompletions, oai_timings.as_bytes())
                .expect("openai timings prompt_n");
        let oai_t = oai_t_ev.timings.expect("oai timings");
        assert_eq!(oai_t.tokens_cached, Some(147));
        assert_eq!(oai_t.tokens_evaluated, Some(15));
        assert_eq!(oai_t.tokens_predicted, Some(23));
        assert_eq!(oai_t.truncated, Some(true));

        let oai_trunc_only =
            br#"{"choices":[{"index":0,"delta":{"content":"hi"},"finish_reason":null}],"truncated":false}"#;
        let oai_trunc_ev = parse_sse_json_event(WireDialect::OpenAiChatCompletions, oai_trunc_only)
            .expect("openai root truncated without timings");
        assert_eq!(oai_trunc_ev.timings.and_then(|x| x.truncated), Some(false));

        let root_only_native =
            br#"{"content":"x","stop":true,"tokens_evaluated":42,"tokens_predicted":1}"#;
        let rn_ev = parse_sse_json_event(WireDialect::NativeCompletion, root_only_native)
            .expect("native root tokens_evaluated");
        assert_eq!(rn_ev.timings.and_then(|x| x.tokens_evaluated), Some(42));

        // Null `stop` behaves consistently with `stopped_limit` (non-terminal), while non-bool fails.
        let null_stop_ev = parse_sse_json_event(
            WireDialect::NativeCompletion,
            br#"{"content":"ok","stop":null,"stopped_limit":null}"#,
        )
        .expect("null stop parses as false");
        assert_eq!(null_stop_ev.text, "ok");
        assert_eq!(null_stop_ev.finish_reason, None);
        assert!(
            parse_sse_json_event(
                WireDialect::NativeCompletion,
                br#"{"content":"x","stop":"yes"}"#,
            )
            .is_err()
        );
        // Multi-subtoken joint logprob = 0.0 + (-0.5) = -0.5, and more-uncertain 2nd
        // sub-token distribution (margin 0.02 vs 1.38) wins for PublicStreamArbiter sensitivity.
        assert_eq!(ev.logprob, Some(-0.5));
        assert_eq!(ev.top_candidates.len(), 2);
        assert_eq!(ev.top_candidates[0].token, "b1");
        assert_eq!(ev.top_candidates[1].token, "b2");

        // OpenAI null logprob & multi-subtoken content aggregation.
        let oai_null = concat!(
            r#"{"choices":[{"delta":{"content":"\u65E5"},"finish_reason":null,"#,
            r#""logprobs":{"content":[{"logprob":null,"top_logprobs":null},"#,
            r#"{"logprob":-0.25,"top_logprobs":[{"token":"sub","logprob":-0.25}]}]}}]}"#,
        );
        let oai_ev = parse_sse_json_event(WireDialect::OpenAiChatCompletions, oai_null.as_bytes())
            .expect("openai null logprobs");
        assert_eq!(oai_ev.logprob, Some(-0.25));
        assert_eq!(oai_ev.top_candidates.len(), 1);
        assert_eq!(oai_ev.top_candidates[0].token, "sub");

        // UTF-8 splice guard: 63 bytes (21 x 3-byte kanji) + 1 more 3-byte kanji (exceeds
        // 64 B) + trailing ASCII "XYZ" must NOT splice "XYZ" onto the 63-byte prefix.
        let splice_tok = format!("{}XYZ", "\u{6771}".repeat(22));
        let splice_wire = format!(
            concat!(
                r#"{{"content":"x","completion_probabilities":["#,
                r#"{{"top_logprobs":[{{"token":"{tok}","logprob":-0.1}}]}}]}}"#,
            ),
            tok = splice_tok,
        );
        let splice_ev = parse_sse_json_event(WireDialect::NativeCompletion, splice_wire.as_bytes())
            .expect("splice guard parse");
        assert_eq!(splice_ev.top_candidates[0].token.len(), 63);
        assert!(!splice_ev.top_candidates[0].token.contains('X'));
    }
}
