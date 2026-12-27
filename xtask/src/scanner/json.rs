// name: xtask/src/scanner/json.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Minimal zero-dependency RFC 8259 JSON parser used by write-only benchmark sinks.

use std::collections::BTreeMap;

/// Parsed JSON value tree with deterministic [`BTreeMap`] object ordering.
#[derive(Debug, Clone, PartialEq)]
pub enum JsonValue {
    /// JSON `null`.
    Null,
    /// JSON boolean (`true` / `false`).
    Bool(bool),
    /// JSON number preserving both parsed `f64` and exact source text for verbatim formatting.
    Number(f64, String),
    /// Decoded UTF-8 JSON string.
    String(String),
    /// Ordered JSON array.
    Array(Vec<JsonValue>),
    /// Deterministically ordered JSON object.
    Object(BTreeMap<String, JsonValue>),
}

impl JsonValue {
    /// Returns the object member `key` if `self` is a JSON object containing `key`.
    pub fn get(&self, key: &str) -> Option<&Self> {
        match self {
            Self::Object(map) => map.get(key),
            _ => None,
        }
    }

    /// Returns the inner string slice if `self` is [`JsonValue::String`].
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    /// Returns the inner boolean if `self` is [`JsonValue::Bool`].
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            _ => None,
        }
    }

    /// Returns the inner float if `self` is [`JsonValue::Number`].
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Number(n, _) => Some(*n),
            _ => None,
        }
    }

    /// Returns the inner exact raw numeric text if `self` is [`JsonValue::Number`].
    pub fn as_raw_number(&self) -> Option<&str> {
        match self {
            Self::Number(_, raw) => Some(raw.as_str()),
            _ => None,
        }
    }

    /// Returns the inner integer if `self` is a non-negative whole [`JsonValue::Number`].
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Self::Number(_, raw) => raw.parse::<u64>().ok(),
            _ => None,
        }
    }

    /// Returns the inner slice if `self` is [`JsonValue::Array`].
    pub fn as_array(&self) -> Option<&[JsonValue]> {
        match self {
            Self::Array(arr) => Some(arr.as_slice()),
            _ => None,
        }
    }

    /// Returns the inner map if `self` is [`JsonValue::Object`].
    pub fn as_object(&self) -> Option<&BTreeMap<String, JsonValue>> {
        match self {
            Self::Object(map) => Some(map),
            _ => None,
        }
    }
}

struct JsonParser<'a> {
    src: &'a str,
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn new(src: &'a str) -> Self {
        Self {
            src,
            bytes: src.as_bytes(),
            pos: 0,
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len()
            && matches!(self.bytes[self.pos], b' ' | b'\t' | b'\n' | b'\r')
        {
            self.pos += 1;
        }
    }

    fn parse_value(&mut self, depth: usize) -> Result<JsonValue, String> {
        if depth > 64 {
            return Err("JSON nesting depth exceeded 64".to_string());
        }
        self.skip_ws();
        if self.pos >= self.bytes.len() {
            return Err("unexpected end of JSON input".to_string());
        }
        match self.bytes[self.pos] {
            b'n' => self.parse_literal("null", JsonValue::Null),
            b't' => self.parse_literal("true", JsonValue::Bool(true)),
            b'f' => self.parse_literal("false", JsonValue::Bool(false)),
            b'"' => self.parse_string().map(JsonValue::String),
            b'[' => self.parse_array(depth + 1),
            b'{' => self.parse_object(depth + 1),
            b'-' | b'0'..=b'9' => self.parse_number(),
            other => Err(format!(
                "unexpected byte `{}` at JSON offset {}",
                other as char, self.pos
            )),
        }
    }

    fn parse_literal(&mut self, lit: &str, val: JsonValue) -> Result<JsonValue, String> {
        if self.src[self.pos..].starts_with(lit) {
            self.pos += lit.len();
            Ok(val)
        } else {
            Err(format!("expected `{lit}` at JSON offset {}", self.pos))
        }
    }

    fn parse_hex4(&mut self) -> Result<u16, String> {
        if self.pos + 4 > self.bytes.len() {
            return Err("truncated \\uXXXX escape in JSON string".to_string());
        }
        let hex = &self.src[self.pos..self.pos + 4];
        self.pos += 4;
        u16::from_str_radix(hex, 16)
            .map_err(|_| format!("invalid \\uXXXX escape `{hex}` in JSON string"))
    }

    fn parse_string(&mut self) -> Result<String, String> {
        if self.bytes.get(self.pos) != Some(&b'"') {
            return Err(format!("expected `\"` at JSON offset {}", self.pos));
        }
        self.pos += 1;
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                self.pos += 1;
                return Ok(out);
            }
            if b == b'\\' {
                self.pos += 1;
                if self.pos >= self.bytes.len() {
                    return Err("unterminated escape in JSON string".to_string());
                }
                let esc = self.bytes[self.pos];
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\u{0008}'),
                    b'f' => out.push('\u{000C}'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let code = self.parse_hex4()?;
                        if (0xD800..=0xDBFF).contains(&code) {
                            if self.src[self.pos..].starts_with("\\u") {
                                self.pos += 2;
                                let low = self.parse_hex4()?;
                                if (0xDC00..=0xDFFF).contains(&low) {
                                    let combined = 0x1_0000
                                        + (((u32::from(code) - 0xD800) << 10)
                                            | (u32::from(low) - 0xDC00));
                                    if let Some(ch) = char::from_u32(combined) {
                                        out.push(ch);
                                        continue;
                                    }
                                }
                            }
                            return Err("invalid UTF-16 surrogate pair in JSON string".to_string());
                        }
                        let ch = char::from_u32(u32::from(code))
                            .ok_or_else(|| format!("invalid Unicode scalar 0x{code:04X}"))?;
                        out.push(ch);
                    }
                    other => {
                        return Err(format!("invalid JSON string escape `\\{}`", other as char));
                    }
                }
            } else {
                let ch = self.src[self.pos..]
                    .chars()
                    .next()
                    .ok_or_else(|| "invalid UTF-8 in JSON string".to_string())?;
                out.push(ch);
                self.pos += ch.len_utf8();
            }
        }
        Err("unterminated JSON string".to_string())
    }

    fn parse_number(&mut self) -> Result<JsonValue, String> {
        let start = self.pos;
        if self.bytes.get(self.pos) == Some(&b'-') {
            self.pos += 1;
        }
        if self.pos >= self.bytes.len() || !self.bytes[self.pos].is_ascii_digit() {
            return Err(format!("invalid JSON number at offset {start}"));
        }
        if self.bytes[self.pos] == b'0' {
            self.pos += 1;
        } else {
            while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
                self.pos += 1;
            }
        }
        if self.bytes.get(self.pos) == Some(&b'.') {
            self.pos += 1;
            if self.pos >= self.bytes.len() || !self.bytes[self.pos].is_ascii_digit() {
                return Err(format!("invalid fractional JSON number at offset {start}"));
            }
            while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
                self.pos += 1;
            }
        }
        if matches!(self.bytes.get(self.pos), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.bytes.get(self.pos), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if self.pos >= self.bytes.len() || !self.bytes[self.pos].is_ascii_digit() {
                return Err(format!("invalid exponent in JSON number at offset {start}"));
            }
            while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
                self.pos += 1;
            }
        }
        let raw = &self.src[start..self.pos];
        let parsed = raw
            .parse::<f64>()
            .map_err(|_| format!("failed to parse JSON number `{raw}`"))?;
        Ok(JsonValue::Number(parsed, raw.to_string()))
    }

    fn parse_array(&mut self, depth: usize) -> Result<JsonValue, String> {
        self.pos += 1;
        let mut items = Vec::new();
        self.skip_ws();
        if self.bytes.get(self.pos) == Some(&b']') {
            self.pos += 1;
            return Ok(JsonValue::Array(items));
        }
        loop {
            items.push(self.parse_value(depth)?);
            self.skip_ws();
            match self.bytes.get(self.pos) {
                Some(&b',') => {
                    self.pos += 1;
                }
                Some(&b']') => {
                    self.pos += 1;
                    return Ok(JsonValue::Array(items));
                }
                _ => {
                    return Err(format!(
                        "expected `,` or `]` in JSON array at offset {}",
                        self.pos
                    ));
                }
            }
        }
    }

    fn parse_object(&mut self, depth: usize) -> Result<JsonValue, String> {
        self.pos += 1;
        let mut map = BTreeMap::new();
        self.skip_ws();
        if self.bytes.get(self.pos) == Some(&b'}') {
            self.pos += 1;
            return Ok(JsonValue::Object(map));
        }
        loop {
            self.skip_ws();
            let key = self.parse_string()?;
            self.skip_ws();
            if self.bytes.get(self.pos) != Some(&b':') {
                return Err(format!("expected `:` after JSON key `{key}`"));
            }
            self.pos += 1;
            let val = self.parse_value(depth)?;
            if map.contains_key(&key) {
                return Err(format!("duplicate JSON object key `{key}`"));
            }
            map.insert(key, val);
            self.skip_ws();
            match self.bytes.get(self.pos) {
                Some(&b',') => {
                    self.pos += 1;
                }
                Some(&b'}') => {
                    self.pos += 1;
                    return Ok(JsonValue::Object(map));
                }
                _ => {
                    return Err(format!(
                        "expected `,` or `}}` in JSON object at offset {}",
                        self.pos
                    ));
                }
            }
        }
    }
}

/// Parses a complete UTF-8 JSON document with zero external dependencies.
pub fn parse_json(text: &str) -> Result<JsonValue, String> {
    let mut parser = JsonParser::new(text);
    let value = parser.parse_value(0)?;
    parser.skip_ws();
    if parser.pos != parser.bytes.len() {
        return Err(format!("trailing JSON content at offset {}", parser.pos));
    }
    Ok(value)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn json_parser_handles_nested_structures_escapes_and_rejects_malformed() {
        let sample = r#"{
            "id": "demo",
            "git_dirty": false,
            "score": -3.6636,
            "counts": [17, 19],
            "note": "line\n\"quoted\"\u0020ok",
            "empty": null
        }"#;
        let v = parse_json(sample).expect("parse valid json");
        assert_eq!(v.get("id").and_then(JsonValue::as_str), Some("demo"));
        assert_eq!(v.get("git_dirty").and_then(JsonValue::as_bool), Some(false));
        assert_eq!(
            v.get("score").and_then(JsonValue::as_raw_number),
            Some("-3.6636")
        );
        assert_eq!(
            v.get("counts")
                .and_then(JsonValue::as_array)
                .map(|a| a.iter().filter_map(JsonValue::as_u64).collect::<Vec<_>>()),
            Some(vec![17, 19])
        );
        assert_eq!(
            v.get("note").and_then(JsonValue::as_str),
            Some("line\n\"quoted\" ok")
        );
        assert_eq!(v.get("empty"), Some(&JsonValue::Null));

        assert!(parse_json("{\"a\": 1,} ").is_err());
        assert!(parse_json("{\"a\": 1} trailing").is_err());
        assert!(parse_json("{\"ok\": false, \"ok\": true}").is_err());
    }
}
