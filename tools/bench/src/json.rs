// name: tools/bench/src/json.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Zero-dependency RFC 8259 JSON value, parser, serializer, and FIPS 180-4 SHA-256 digest helpers.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs::File;
use std::io::Read;
use std::path::Path;

/// Maximum JSON container nesting depth accepted by [`parse_json`] (`64`).
pub const MAX_JSON_DEPTH: usize = 64;

/// Zero-dependency RFC 8259 JSON value tree with deterministic sorted object keys.
#[derive(Debug, Clone)]
pub enum JsonValue {
    /// JSON `null`.
    Null,
    /// JSON boolean.
    Bool(bool),
    /// Signed 64-bit integer number.
    Int(i64),
    /// Unsigned 64-bit integer number (preserves full 64-bit precision above `i64::MAX`).
    UInt(u64),
    /// Finite IEEE-754 floating-point number.
    Float(f64),
    /// UTF-8 JSON string.
    Str(String),
    /// Ordered JSON array.
    Array(Vec<JsonValue>),
    /// Deterministically sorted JSON object.
    Object(BTreeMap<String, JsonValue>),
}

impl PartialEq for JsonValue {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Null, Self::Null) => true,
            (Self::Bool(a), Self::Bool(b)) => a == b,
            (Self::Int(a), Self::Int(b)) => a == b,
            (Self::UInt(a), Self::UInt(b)) => a == b,
            (Self::Int(a), Self::UInt(b)) => *a >= 0 && (*a as u64) == *b,
            (Self::UInt(a), Self::Int(b)) => *b >= 0 && *a == (*b as u64),
            (Self::Float(a), Self::Float(b)) => a == b,
            (Self::Str(a), Self::Str(b)) => a == b,
            (Self::Array(a), Self::Array(b)) => a == b,
            (Self::Object(a), Self::Object(b)) => a == b,
            _ => false,
        }
    }
}

impl JsonValue {
    /// Constructs a canonical integer [`JsonValue`] from `u64` without 64-bit precision loss.
    #[must_use]
    pub fn from_u64(v: u64) -> Self {
        match i64::try_from(v) {
            Ok(i) => Self::Int(i),
            Err(_) => Self::UInt(v),
        }
    }

    /// Returns the inner string slice when this value is [`JsonValue::Str`].
    #[must_use]
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    /// Returns the inner boolean when this value is [`JsonValue::Bool`].
    #[must_use]
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            _ => None,
        }
    }

    /// Returns the exact signed integer value when representable as `i64`.
    #[must_use]
    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Self::Int(v) => Some(*v),
            Self::UInt(v) => i64::try_from(*v).ok(),
            _ => None,
        }
    }

    /// Returns the exact unsigned integer value when representable as `u64`.
    #[must_use]
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Self::UInt(v) => Some(*v),
            Self::Int(v) => u64::try_from(*v).ok(),
            _ => None,
        }
    }

    /// Returns a finite `f64` when this value is numeric (`Int`, `UInt`, or finite `Float`).
    #[must_use]
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Int(v) => Some(*v as f64),
            Self::UInt(v) => Some(*v as f64),
            Self::Float(v) if v.is_finite() => Some(*v),
            _ => None,
        }
    }

    /// Returns the inner array slice when this value is [`JsonValue::Array`].
    #[must_use]
    pub fn as_array(&self) -> Option<&[JsonValue]> {
        match self {
            Self::Array(items) => Some(items.as_slice()),
            _ => None,
        }
    }

    /// Returns the inner object map when this value is [`JsonValue::Object`].
    #[must_use]
    pub fn as_object(&self) -> Option<&BTreeMap<String, JsonValue>> {
        match self {
            Self::Object(map) => Some(map),
            _ => None,
        }
    }

    /// Looks up a key when this value is [`JsonValue::Object`].
    #[must_use]
    pub fn get(&self, key: &str) -> Option<&JsonValue> {
        self.as_object()?.get(key)
    }

    /// Renders compact UTF-8 JSON (`ensure_ascii = false`).
    #[must_use]
    pub fn to_compact_json(&self) -> String {
        let mut out = String::new();
        write_json(self, &mut out, None, 0, false);
        out
    }

    /// Renders compact ASCII-escaped JSON (`ensure_ascii = true`).
    #[must_use]
    pub fn to_compact_json_ascii(&self) -> String {
        let mut out = String::new();
        write_json(self, &mut out, None, 0, true);
        out
    }

    /// Renders pretty 2-space indented UTF-8 JSON.
    #[must_use]
    pub fn to_pretty_json(&self) -> String {
        let mut out = String::new();
        write_json(self, &mut out, Some(2), 0, false);
        out
    }
}

/// Parses a single RFC 8259 JSON document fail-closed (rejects trailing tokens and non-finite nums).
///
/// # Errors
/// Returns a descriptive error string on malformed syntax, invalid escapes, or depth overflow.
pub fn parse_json(input: &str) -> Result<JsonValue, String> {
    let mut parser = JsonParser::new(input);
    let value = parser.parse_value(0)?;
    parser.skip_ws();
    if parser.pos != parser.bytes.len() {
        return Err(format!(
            "trailing bytes after JSON value at byte {}",
            parser.pos
        ));
    }
    Ok(value)
}

/// Parses an RFC 8259 JSON document while recording the insertion-ordered key list for every
/// JSON object stored under a member named `target_key`.
///
/// # Errors
/// Returns a descriptive error on invalid JSON syntax or nesting depth overflow.
pub fn parse_json_with_key_orders(
    input: &str,
    target_key: &str,
) -> Result<(JsonValue, Vec<Vec<String>>), String> {
    let mut parser = JsonParser::new(input);
    parser.record_key_order_for = Some(target_key);
    let value = parser.parse_value(0)?;
    parser.skip_ws();
    if parser.pos != parser.bytes.len() {
        return Err(format!(
            "trailing bytes after JSON value at byte {}",
            parser.pos
        ));
    }
    Ok((value, parser.recorded_key_orders))
}

struct JsonParser<'a> {
    src: &'a str,
    bytes: &'a [u8],
    pos: usize,
    record_key_order_for: Option<&'a str>,
    recorded_key_orders: Vec<Vec<String>>,
}

impl<'a> JsonParser<'a> {
    const fn new(src: &'a str) -> Self {
        Self {
            src,
            bytes: src.as_bytes(),
            pos: 0,
            record_key_order_for: None,
            recorded_key_orders: Vec::new(),
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len()
            && matches!(self.bytes[self.pos], b' ' | b'\t' | b'\r' | b'\n')
        {
            self.pos += 1;
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn parse_value(&mut self, depth: usize) -> Result<JsonValue, String> {
        if depth > MAX_JSON_DEPTH {
            return Err(format!("JSON nesting depth exceeded {MAX_JSON_DEPTH}"));
        }
        self.skip_ws();
        let Some(b) = self.peek() else {
            return Err("unexpected end of JSON input".to_string());
        };
        match b {
            b'n' => self.expect_literal(b"null").map(|()| JsonValue::Null),
            b't' => self.expect_literal(b"true").map(|()| JsonValue::Bool(true)),
            b'f' => self
                .expect_literal(b"false")
                .map(|()| JsonValue::Bool(false)),
            b'"' => self.parse_string().map(JsonValue::Str),
            b'[' => self.parse_array(depth + 1),
            b'{' => self.parse_object(depth + 1, false),
            b'-' | b'0'..=b'9' => self.parse_number(),
            other => Err(format!(
                "unexpected JSON byte 0x{other:02x} at byte {}",
                self.pos
            )),
        }
    }

    fn expect_literal(&mut self, lit: &[u8]) -> Result<(), String> {
        if self.bytes.get(self.pos..self.pos + lit.len()) == Some(lit) {
            self.pos += lit.len();
            Ok(())
        } else {
            Err(format!("invalid JSON literal at byte {}", self.pos))
        }
    }

    fn parse_hex4(&mut self) -> Result<u16, String> {
        if self.pos + 4 > self.bytes.len() {
            return Err(format!("truncated unicode escape at byte {}", self.pos));
        }
        let raw = &self.bytes[self.pos..self.pos + 4];
        if !raw.iter().all(u8::is_ascii_hexdigit) {
            return Err(format!("invalid unicode escape at byte {}", self.pos));
        }
        let slice = &self.src[self.pos..self.pos + 4];
        self.pos += 4;
        u16::from_str_radix(slice, 16)
            .map_err(|_| format!("invalid unicode escape `{slice}` at byte {}", self.pos - 4))
    }

    fn parse_string(&mut self) -> Result<String, String> {
        if self.peek() != Some(b'"') {
            return Err(format!("expected `\"` at byte {}", self.pos));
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
                let Some(esc) = self.peek() else {
                    return Err("unterminated escape sequence in JSON string".to_string());
                };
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
                            if self.bytes.get(self.pos..self.pos + 2) != Some(b"\\u") {
                                return Err(format!(
                                    "unpaired high surrogate U+{code:04X} at byte {}",
                                    self.pos
                                ));
                            }
                            self.pos += 2;
                            let low = self.parse_hex4()?;
                            if !(0xDC00..=0xDFFF).contains(&low) {
                                return Err(format!(
                                    "invalid low surrogate U+{low:04X} at byte {}",
                                    self.pos
                                ));
                            }
                            let combined = 0x10000
                                + (((u32::from(code) - 0xD800) << 10) | (u32::from(low) - 0xDC00));
                            let Some(ch) = char::from_u32(combined) else {
                                return Err(format!("invalid scalar value U+{combined:04X}"));
                            };
                            out.push(ch);
                        } else if (0xDC00..=0xDFFF).contains(&code) {
                            return Err(format!("unexpected low surrogate U+{code:04X}"));
                        } else {
                            let Some(ch) = char::from_u32(u32::from(code)) else {
                                return Err(format!("invalid unicode scalar U+{code:04X}"));
                            };
                            out.push(ch);
                        }
                    }
                    other => {
                        return Err(format!(
                            "invalid JSON escape `\\x{other:02x}` at byte {}",
                            self.pos - 1
                        ));
                    }
                }
                continue;
            }
            if b < 0x20 {
                return Err(format!("unescaped control byte 0x{b:02x} in JSON string"));
            }
            let Some(ch) = self.src[self.pos..].chars().next() else {
                return Err("unexpected UTF-8 boundary in JSON string".to_string());
            };
            out.push(ch);
            self.pos += ch.len_utf8();
        }
        Err("unterminated JSON string".to_string())
    }

    fn parse_number(&mut self) -> Result<JsonValue, String> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        match self.peek() {
            Some(b'0') => self.pos += 1,
            Some(b'1'..=b'9') => {
                self.pos += 1;
                while self.peek().is_some_and(|b| b.is_ascii_digit()) {
                    self.pos += 1;
                }
            }
            _ => return Err(format!("invalid JSON number at byte {start}")),
        }
        let mut is_float = false;
        if self.peek() == Some(b'.') {
            is_float = true;
            self.pos += 1;
            if !self.peek().is_some_and(|b| b.is_ascii_digit()) {
                return Err(format!(
                    "missing fractional digits in JSON number at byte {start}"
                ));
            }
            while self.peek().is_some_and(|b| b.is_ascii_digit()) {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            is_float = true;
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !self.peek().is_some_and(|b| b.is_ascii_digit()) {
                return Err(format!(
                    "missing exponent digits in JSON number at byte {start}"
                ));
            }
            while self.peek().is_some_and(|b| b.is_ascii_digit()) {
                self.pos += 1;
            }
        }
        let slice = &self.src[start..self.pos];
        if !is_float {
            if let Ok(v) = slice.parse::<i64>() {
                return Ok(JsonValue::Int(v));
            }
            if !slice.starts_with('-')
                && let Ok(v) = slice.parse::<u64>()
            {
                return Ok(JsonValue::UInt(v));
            }
        }
        let f = slice
            .parse::<f64>()
            .map_err(|_| format!("invalid JSON float `{slice}` at byte {start}"))?;
        if !f.is_finite() {
            return Err(format!("non-finite JSON float `{slice}` at byte {start}"));
        }
        Ok(JsonValue::Float(f))
    }

    fn parse_array(&mut self, depth: usize) -> Result<JsonValue, String> {
        if depth > MAX_JSON_DEPTH {
            return Err(format!("JSON nesting depth exceeded {MAX_JSON_DEPTH}"));
        }
        self.pos += 1;
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonValue::Array(items));
        }
        loop {
            items.push(self.parse_value(depth)?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(JsonValue::Array(items));
                }
                _ => {
                    return Err(format!(
                        "expected `,` or `]` in JSON array at byte {}",
                        self.pos
                    ));
                }
            }
        }
    }

    fn parse_object(&mut self, depth: usize, record_keys: bool) -> Result<JsonValue, String> {
        if depth > MAX_JSON_DEPTH {
            return Err(format!("JSON nesting depth exceeded {MAX_JSON_DEPTH}"));
        }
        self.pos += 1;
        let mut map = BTreeMap::new();
        let mut ordered_keys = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            if record_keys {
                self.recorded_key_orders.push(ordered_keys);
            }
            return Ok(JsonValue::Object(map));
        }
        loop {
            self.skip_ws();
            let key = self.parse_string()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(format!(
                    "expected `:` after JSON object key at byte {}",
                    self.pos
                ));
            }
            self.pos += 1;
            self.skip_ws();
            let record_child = self.record_key_order_for == Some(key.as_str());
            let val = if record_child && self.peek() == Some(b'{') {
                if depth + 1 > MAX_JSON_DEPTH {
                    return Err(format!("JSON nesting depth exceeded {MAX_JSON_DEPTH}"));
                }
                self.parse_object(depth + 1, true)?
            } else {
                self.parse_value(depth)?
            };
            if record_keys && !ordered_keys.iter().any(|k| k == &key) {
                ordered_keys.push(key.clone());
            }
            map.insert(key, val);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    if record_keys {
                        self.recorded_key_orders.push(ordered_keys);
                    }
                    return Ok(JsonValue::Object(map));
                }
                _ => {
                    return Err(format!(
                        "expected `,` or `}}` in JSON object at byte {}",
                        self.pos
                    ));
                }
            }
        }
    }
}

fn write_escaped_str(s: &str, out: &mut String, ensure_ascii: bool) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{0008}' => out.push_str("\\b"),
            '\u{000C}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c if ensure_ascii && !c.is_ascii() => {
                let mut units = [0u16; 2];
                for u in c.encode_utf16(&mut units) {
                    let _ = write!(out, "\\u{u:04x}");
                }
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn write_json(
    val: &JsonValue,
    out: &mut String,
    indent: Option<usize>,
    level: usize,
    ensure_ascii: bool,
) {
    match val {
        JsonValue::Null => out.push_str("null"),
        JsonValue::Bool(true) => out.push_str("true"),
        JsonValue::Bool(false) => out.push_str("false"),
        JsonValue::Int(v) => {
            let _ = write!(out, "{v}");
        }
        JsonValue::UInt(v) => {
            let _ = write!(out, "{v}");
        }
        JsonValue::Float(v) => {
            if !v.is_finite() {
                out.push_str("null");
            } else {
                let clean = if *v == 0.0 { 0.0 } else { *v };
                let s = format!("{clean}");
                out.push_str(&s);
                if !s.contains('.') && !s.contains('e') && !s.contains('E') {
                    out.push_str(".0");
                }
            }
        }
        JsonValue::Str(s) => write_escaped_str(s, out, ensure_ascii),
        JsonValue::Array(items) => {
            if items.is_empty() {
                out.push_str("[]");
                return;
            }
            out.push('[');
            for (idx, item) in items.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                if let Some(step) = indent {
                    out.push('\n');
                    for _ in 0..((level + 1) * step) {
                        out.push(' ');
                    }
                }
                write_json(item, out, indent, level + 1, ensure_ascii);
            }
            if let Some(step) = indent {
                out.push('\n');
                for _ in 0..(level * step) {
                    out.push(' ');
                }
            }
            out.push(']');
        }
        JsonValue::Object(map) => {
            if map.is_empty() {
                out.push_str("{}");
                return;
            }
            out.push('{');
            for (idx, (k, v)) in map.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                if let Some(step) = indent {
                    out.push('\n');
                    for _ in 0..((level + 1) * step) {
                        out.push(' ');
                    }
                }
                write_escaped_str(k, out, ensure_ascii);
                if indent.is_some() {
                    out.push_str(": ");
                } else {
                    out.push(':');
                }
                write_json(v, out, indent, level + 1, ensure_ascii);
            }
            if let Some(step) = indent {
                out.push('\n');
                for _ in 0..(level * step) {
                    out.push(' ');
                }
            }
            out.push('}');
        }
    }
}

const SHA256_K: [u32; 64] = [
    0x428a_2f98,
    0x7137_4491,
    0xb5c0_fbcf,
    0xe9b5_dba5,
    0x3956_c25b,
    0x59f1_11f1,
    0x923f_82a4,
    0xab1c_5ed5,
    0xd807_aa98,
    0x1283_5b01,
    0x2431_85be,
    0x550c_7dc3,
    0x72be_5d74,
    0x80de_b1fe,
    0x9bdc_06a7,
    0xc19b_f174,
    0xe49b_69c1,
    0xefbe_4786,
    0x0fc1_9dc6,
    0x240c_a1cc,
    0x2de9_2c6f,
    0x4a74_84aa,
    0x5cb0_a9dc,
    0x76f9_88da,
    0x983e_5152,
    0xa831_c66d,
    0xb003_27c8,
    0xbf59_7fc7,
    0xc6e0_0bf3,
    0xd5a7_9147,
    0x06ca_6351,
    0x1429_2967,
    0x27b7_0a85,
    0x2e1b_2138,
    0x4d2c_6dfc,
    0x5338_0d13,
    0x650a_7354,
    0x766a_0abb,
    0x81c2_c92e,
    0x9272_2c85,
    0xa2bf_e8a1,
    0xa81a_664b,
    0xc24b_8b70,
    0xc76c_51a3,
    0xd192_e819,
    0xd699_0624,
    0xf40e_3585,
    0x106a_a070,
    0x19a4_c116,
    0x1e37_6c08,
    0x2748_774c,
    0x34b0_bcb5,
    0x391c_0cb3,
    0x4ed8_aa4a,
    0x5b9c_ca4f,
    0x682e_6ff3,
    0x748f_82ee,
    0x78a5_636f,
    0x84c8_7814,
    0x8cc7_0208,
    0x90be_fffa,
    0xa450_6ceb,
    0xbef9_a3f7,
    0xc671_78f2,
];

/// Streaming pure-Rust FIPS 180-4 SHA-256 hasher (`0` external crates, `0` unsafe).
#[derive(Debug, Clone)]
pub struct Sha256Hasher {
    state: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_len: u64,
}

impl Default for Sha256Hasher {
    fn default() -> Self {
        Self::new()
    }
}

impl Sha256Hasher {
    /// Initializes a fresh SHA-256 state with FIPS 180-4 IV constants.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            state: [
                0x6a09_e667,
                0xbb67_ae85,
                0x3c6e_f372,
                0xa54f_f53a,
                0x510e_527f,
                0x9b05_688c,
                0x1f83_d9ab,
                0x5be0_cd19,
            ],
            buf: [0u8; 64],
            buf_len: 0,
            total_len: 0,
        }
    }

    fn compress(state: &mut [u32; 8], block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for (i, &word) in block.as_chunks::<4>().0.iter().enumerate() {
            w[i] = u32::from_be_bytes(word);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        state[0] = state[0].wrapping_add(a);
        state[1] = state[1].wrapping_add(b);
        state[2] = state[2].wrapping_add(c);
        state[3] = state[3].wrapping_add(d);
        state[4] = state[4].wrapping_add(e);
        state[5] = state[5].wrapping_add(f);
        state[6] = state[6].wrapping_add(g);
        state[7] = state[7].wrapping_add(h);
    }

    /// Feeds `data` into the streaming SHA-256 state.
    pub fn update(&mut self, mut data: &[u8]) {
        self.total_len = self.total_len.wrapping_add(data.len() as u64);
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                let block = self.buf;
                Self::compress(&mut self.state, &block);
                self.buf_len = 0;
            }
        }
        let (blocks, rem) = data.as_chunks::<64>();
        for block in blocks {
            Self::compress(&mut self.state, block);
        }
        if !rem.is_empty() {
            self.buf[..rem.len()].copy_from_slice(rem);
            self.buf_len = rem.len();
        }
    }

    /// Finalizes the digest and returns a 64-character lowercase hexadecimal string.
    #[must_use]
    pub fn finalize_hex(mut self) -> String {
        let bit_len = self.total_len.wrapping_mul(8);
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;
        if self.buf_len > 56 {
            self.buf[self.buf_len..64].fill(0);
            let block = self.buf;
            Self::compress(&mut self.state, &block);
            self.buf_len = 0;
        }
        self.buf[self.buf_len..56].fill(0);
        self.buf[56..64].copy_from_slice(&bit_len.to_be_bytes());
        let final_block = self.buf;
        Self::compress(&mut self.state, &final_block);

        let mut hex = String::with_capacity(64);
        for word in self.state {
            let _ = write!(hex, "{word:08x}");
        }
        hex
    }
}

/// Computes lowercase 64-character FIPS 180-4 SHA-256 hex digest over `data`.
#[must_use]
pub fn sha256_hex(data: &[u8]) -> String {
    let mut hasher = Sha256Hasher::new();
    hasher.update(data);
    hasher.finalize_hex()
}

/// Streams a file from disk in 64 KiB chunks and returns its lowercase SHA-256 hex digest.
///
/// # Errors
/// Returns an I/O error message if opening or reading `path` fails.
pub fn sha256_file(path: &Path) -> Result<String, String> {
    let mut file = File::open(path).map_err(|e| format!("failed to open file for SHA-256: {e}"))?;
    let mut hasher = Sha256Hasher::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = file
            .read(&mut buf)
            .map_err(|e| format!("failed to read file for SHA-256: {e}"))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hasher.finalize_hex())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_matches_nist_fips_180_4_standard_vectors() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            sha256_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
        let mut streaming = Sha256Hasher::new();
        for chunk in [
            b"abcdbcde".as_slice(),
            b"cdefdefg",
            b"efghfghighijhijkijkljklmklmnlmnomnopnopq",
        ] {
            streaming.update(chunk);
        }
        assert_eq!(
            streaming.finalize_hex(),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
    }

    #[test]
    fn json_roundtrip_surrogate_pairs_and_fail_closed_rejects() {
        let parsed = parse_json(r#"{"a":1,"b":-2.5,"c":[true,null,"\u3042\uD83D\uDE00"]}"#)
            .expect("valid json");
        assert_eq!(parsed.get("a").and_then(JsonValue::as_i64), Some(1));
        assert_eq!(parsed.get("b").and_then(JsonValue::as_f64), Some(-2.5));
        let arr = parsed
            .get("c")
            .and_then(JsonValue::as_array)
            .expect("array");
        assert_eq!(arr[2].as_str(), Some("\u{3042}\u{1F600}"));
        let ascii = parsed.to_compact_json_ascii();
        assert!(ascii.is_ascii());
        assert_eq!(parse_json(&ascii).expect("ascii roundtrip"), parsed);
        assert!(parse_json(r#"{"a":1} trailing"#).is_err());
        assert!(parse_json(r#""\uD800""#).is_err());
    }

    #[test]
    fn json_u64_boundary_values_roundtrip_without_f64_precision_loss() {
        let cases: &[u64] = &[
            0,
            i64::MAX as u64,
            (i64::MAX as u64) + 1,
            10_753_010_168_175_258_001u64,
            u64::MAX - 1,
            u64::MAX,
        ];
        for &n in cases {
            let raw = format!(r#"{{"digest":{n}}}"#);
            let parsed = parse_json(&raw).expect("parse u64 JSON");
            let field = parsed.get("digest").expect("digest field");
            assert_eq!(field.as_u64(), Some(n));
            if n <= i64::MAX as u64 {
                assert_eq!(field.as_i64(), Some(n as i64));
                assert!(matches!(field, JsonValue::Int(_)));
            } else {
                assert_eq!(field.as_i64(), None);
                assert!(matches!(field, JsonValue::UInt(_)));
            }
            assert_eq!(*field, JsonValue::from_u64(n));
            let serialized = parsed.to_compact_json();
            assert_eq!(serialized, raw);
            let number_text = serialized
                .strip_prefix(r#"{"digest":"#)
                .and_then(|s| s.strip_suffix('}'))
                .expect("digest wrapper");
            assert_eq!(number_text, n.to_string());
            assert!(
                number_text.bytes().all(|b| b.is_ascii_digit()),
                "u64 must serialize as exact integer: {serialized}"
            );
            assert_eq!(parse_json(&serialized).expect("reparse u64"), parsed);
        }
        assert_eq!(JsonValue::Int(42), JsonValue::UInt(42));
        assert_eq!(JsonValue::UInt(42), JsonValue::Int(42));
        assert_ne!(JsonValue::Int(-1), JsonValue::UInt(u64::MAX));
        assert_eq!(JsonValue::Int(-1).as_u64(), None);
        let min_json = format!(r#"{{"min":{}}}"#, i64::MIN);
        assert_eq!(
            parse_json(&min_json)
                .expect("i64::MIN")
                .get("min")
                .and_then(JsonValue::as_i64),
            Some(i64::MIN)
        );
    }
}
