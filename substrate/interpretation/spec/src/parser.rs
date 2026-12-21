// name: substrate/interpretation/spec/src/parser.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Zero-dependency deterministic recursive-descent lexer and parser for `.lmnk 1.0` structure-only
//! boundary blueprints (`#![forbid(unsafe_code)]`, hard DoS caps, line/col spans).

use std::borrow::Cow;
use std::collections::BTreeSet;
use std::fmt;

use crate::ast::{
    LMNK_SPEC_MAX_PARENTS_PER_SPACE, LMNK_SPEC_VERSION_MAJOR, LMNK_SPEC_VERSION_MINOR, LaneDecl,
    ParentDecl, ParentPortRef, PortDecl, ResourceDecl, SpaceDecl, Span, SpecDocument, SpecHash,
    SpecKernelMode, SpecPolicyTag, SpecPortRole, SpecRestrict, SpecRootDomain, SpecTemporalKind,
    SpecZone,
};

/// Hard upper bound on `.lmnk` input UTF-8 byte size (`1 MiB`).
pub const LMNK_SPEC_MAX_INPUT_BYTES: usize = 1024 * 1024;
/// Hard upper bound on lexed `.lmnk` lexemes (`65,536`).
pub const LMNK_SPEC_MAX_LEXEMES: usize = 65_536;
/// Hard upper bound on identifier UTF-8 byte length (`64`).
pub const LMNK_SPEC_MAX_IDENT_LEN: usize = 64;
/// Hard upper bound on declared spaces per document (`4,096`).
pub const LMNK_SPEC_MAX_SPACES: usize = 4_096;
/// Hard upper bound on recursive `space` nesting depth (`16`).
pub const LMNK_SPEC_MAX_NEST_DEPTH: usize = 16;
/// Hard upper bound on top-level `resource` declarations (`256`).
pub const LMNK_SPEC_MAX_RESOURCES: usize = 256;
/// Hard upper bound on ports per space (`16`).
pub const LMNK_SPEC_MAX_PORTS_PER_SPACE: usize = 16;
/// Hard upper bound on lanes per space (`8`).
pub const LMNK_SPEC_MAX_LANES_PER_SPACE: usize = 8;

/// Structured fail-closed error category emitted by `.lmnk 1.0` lexing, parsing, and validation.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpecErrorKind {
    /// Input exceeded a DoS cap (bytes, lexemes, identifier length, spaces, resources, depth).
    LimitExceeded,
    /// Missing or unsupported `lmnk <major>.<minor>` header (only `lmnk 1.0` is accepted).
    UnsupportedVersion,
    /// Lexical error (control character, unterminated string, invalid integer, floating-point literal).
    LexError,
    /// Grammar or unexpected lexeme error.
    SyntaxError,
    /// Duplicate space, resource, port, or lane identifier.
    DuplicateName,
    /// Reference to an unknown parent space, parent port, lane port, or resource.
    UnknownReference,
    /// Malformed BLAKE3 hex digest or duplicate digest property.
    InvalidDigest,
    /// Portable space placed beneath a confined ancestor (breaks `--detach-local` integrity).
    PortableUnderLocalParent,
    /// Multi-parent space omitted `domain` while its parents resolve to distinct root domains.
    AmbiguousInheritedDomain,
    /// Document contains zero spaces or violates structural/cadence/slot invariants.
    InvalidStructure,
}

/// Positioned `.lmnk` diagnostic carrying [`SpecErrorKind`], [`Span`], and English message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpecError {
    /// Error category.
    pub kind: SpecErrorKind,
    /// Source line/column span.
    pub span: Span,
    /// Human-readable English diagnostic.
    pub message: String,
}

impl SpecError {
    /// Constructs a [`SpecError`].
    #[must_use]
    pub fn new(kind: SpecErrorKind, span: Span, message: impl Into<String>) -> Self {
        Self {
            kind,
            span,
            message: message.into(),
        }
    }
}

impl fmt::Display for SpecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {:?}: {}", self.span, self.kind, self.message)
    }
}

impl std::error::Error for SpecError {}

#[derive(Debug, Clone, PartialEq, Eq)]
enum LexemeKind<'a> {
    Ident(&'a str),
    Str(Cow<'a, str>),
    Int(u32),
    Quantity(u32, &'a str),
    Version(u16, u16),
    LBrace,
    RBrace,
    Eq,
    Pipe,
    Colon,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct Lexeme<'a> {
    kind: LexemeKind<'a>,
    span: Span,
}

fn push_lexeme<'a>(out: &mut Vec<Lexeme<'a>>, lex: Lexeme<'a>) -> Result<(), SpecError> {
    if out.len() >= LMNK_SPEC_MAX_LEXEMES {
        return Err(SpecError::new(
            SpecErrorKind::LimitExceeded,
            lex.span,
            format!(".lmnk lexeme count exceeds maximum {LMNK_SPEC_MAX_LEXEMES}"),
        ));
    }
    out.push(lex);
    Ok(())
}

fn is_disallowed_spec_scalar(ch: char) -> bool {
    let is_disallowed_ctrl = ch.is_control() && ch != '\t' && ch != '\n' && ch != '\r';
    let is_bidi = matches!(
        ch,
        '\u{202A}'..='\u{202E}' | '\u{2066}'..='\u{2069}' | '\u{200E}' | '\u{200F}' | '\u{061C}'
    );
    let is_zero_width_or_bom = matches!(ch, '\u{200B}'..='\u{200D}' | '\u{FEFF}');
    is_disallowed_ctrl || is_bidi || is_zero_width_or_bom
}

fn reject_disallowed_scalars(src: &str) -> Result<(), SpecError> {
    let mut line = 1usize;
    let mut col = 1usize;
    for ch in src.chars() {
        if is_disallowed_spec_scalar(ch) {
            return Err(SpecError::new(
                SpecErrorKind::LexError,
                Span { line, col },
                format!(
                    "disallowed invisible, BiDi, BOM, or control scalar U+{:04X} in .lmnk input",
                    ch as u32
                ),
            ));
        }
        if ch == '\n' {
            line += 1;
            col = 1;
        } else {
            col += 1;
        }
    }
    Ok(())
}

fn parse_decimal_u32(raw: &str, span: Span) -> Result<u32, SpecError> {
    let parse_err = || {
        SpecError::new(
            SpecErrorKind::LexError,
            span,
            format!("invalid unsigned 32-bit integer literal `{raw}`"),
        )
    };
    if raw.is_empty()
        || raw.starts_with('_')
        || raw.ends_with('_')
        || raw.contains("__")
        || !raw.bytes().all(|b| b.is_ascii_digit() || b == b'_')
    {
        return Err(parse_err());
    }
    let cleaned: String = raw.chars().filter(|&ch| ch != '_').collect();
    cleaned.parse::<u32>().map_err(|_| parse_err())
}

fn parse_header_version(raw: &str, span: Span) -> Result<(u16, u16), SpecError> {
    let ver_err = || {
        SpecError::new(
            SpecErrorKind::UnsupportedVersion,
            span,
            format!(
                "unsupported .lmnk version `{raw}`, expected `{LMNK_SPEC_VERSION_MAJOR}.{LMNK_SPEC_VERSION_MINOR}`"
            ),
        )
    };
    let mut parts = raw.split('.');
    let Some(maj_str) = parts.next() else {
        return Err(ver_err());
    };
    let Some(min_str) = parts.next() else {
        return Err(ver_err());
    };
    if parts.next().is_some()
        || maj_str.is_empty()
        || min_str.is_empty()
        || !maj_str.bytes().all(|b| b.is_ascii_digit())
        || !min_str.bytes().all(|b| b.is_ascii_digit())
    {
        return Err(ver_err());
    }
    let major = maj_str.parse::<u16>().map_err(|_| ver_err())?;
    let minor = min_str.parse::<u16>().map_err(|_| ver_err())?;
    Ok((major, minor))
}

fn lex(src: &str) -> Result<Vec<Lexeme<'_>>, SpecError> {
    if src.len() > LMNK_SPEC_MAX_INPUT_BYTES {
        return Err(SpecError::new(
            SpecErrorKind::LimitExceeded,
            Span { line: 1, col: 1 },
            format!(
                ".lmnk input size ({} B) exceeds maximum {LMNK_SPEC_MAX_INPUT_BYTES}",
                src.len()
            ),
        ));
    }
    reject_disallowed_scalars(src)?;

    let bytes = src.as_bytes();
    let mut i = 0usize;
    let mut line = 1usize;
    let mut col = 1usize;
    let mut out = Vec::new();

    while i < bytes.len() {
        let b = bytes[i];
        if b == b'\n' {
            i += 1;
            line += 1;
            col = 1;
            continue;
        }
        if b == b' ' || b == b'\t' || b == b'\r' {
            i += 1;
            col += 1;
            continue;
        }
        // `.lmnk 1.0` supports `//` line comments exclusively.
        if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
                col += 1;
            }
            continue;
        }

        let span = Span { line, col };
        match b {
            b'{' => {
                push_lexeme(
                    &mut out,
                    Lexeme {
                        kind: LexemeKind::LBrace,
                        span,
                    },
                )?;
                i += 1;
                col += 1;
            }
            b'}' => {
                push_lexeme(
                    &mut out,
                    Lexeme {
                        kind: LexemeKind::RBrace,
                        span,
                    },
                )?;
                i += 1;
                col += 1;
            }
            b'=' => {
                push_lexeme(
                    &mut out,
                    Lexeme {
                        kind: LexemeKind::Eq,
                        span,
                    },
                )?;
                i += 1;
                col += 1;
            }
            b'|' => {
                push_lexeme(
                    &mut out,
                    Lexeme {
                        kind: LexemeKind::Pipe,
                        span,
                    },
                )?;
                i += 1;
                col += 1;
            }
            b':' => {
                push_lexeme(
                    &mut out,
                    Lexeme {
                        kind: LexemeKind::Colon,
                        span,
                    },
                )?;
                i += 1;
                col += 1;
            }
            b'"' => {
                i += 1;
                col += 1;
                let start = i;
                let mut seg_start = i;
                let mut unescaped: Option<String> = None;
                while i < bytes.len() && bytes[i] != b'"' {
                    let ch = bytes[i];
                    if ch == b'\n' {
                        return Err(SpecError::new(
                            SpecErrorKind::LexError,
                            span,
                            "unterminated string literal",
                        ));
                    }
                    if ch < 0x20 || ch == 0x7F {
                        return Err(SpecError::new(
                            SpecErrorKind::LexError,
                            Span { line, col },
                            format!("disallowed control byte 0x{ch:02X} in string literal"),
                        ));
                    }
                    if ch == b'\\' {
                        let esc_span = Span { line, col };
                        let buf = unescaped.get_or_insert_with(|| src[start..i].to_string());
                        if seg_start != start && i > seg_start {
                            buf.push_str(&src[seg_start..i]);
                        }
                        i += 1;
                        col += 1;
                        if i >= bytes.len() {
                            return Err(SpecError::new(
                                SpecErrorKind::LexError,
                                esc_span,
                                "unterminated escape sequence in string literal",
                            ));
                        }
                        let decoded = match bytes[i] {
                            b'"' => '"',
                            b'\\' => '\\',
                            b'n' => '\n',
                            b'r' => '\r',
                            b't' => '\t',
                            other => {
                                return Err(SpecError::new(
                                    SpecErrorKind::LexError,
                                    esc_span,
                                    format!(
                                        "unsupported escape sequence `\\{}` in string literal",
                                        other as char
                                    ),
                                ));
                            }
                        };
                        buf.push(decoded);
                        i += 1;
                        col += 1;
                        seg_start = i;
                        continue;
                    }
                    i += 1;
                    col += 1;
                }
                if i >= bytes.len() {
                    return Err(SpecError::new(
                        SpecErrorKind::LexError,
                        span,
                        "unterminated string literal at EOF",
                    ));
                }
                let text = match unescaped {
                    Some(mut buf) => {
                        if i > seg_start {
                            buf.push_str(&src[seg_start..i]);
                        }
                        Cow::Owned(buf)
                    }
                    None => Cow::Borrowed(&src[start..i]),
                };
                i += 1;
                col += 1;
                push_lexeme(
                    &mut out,
                    Lexeme {
                        kind: LexemeKind::Str(text),
                        span,
                    },
                )?;
            }
            c if c.is_ascii_digit() => {
                let start = i;
                while i < bytes.len()
                    && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_' || bytes[i] == b'.')
                {
                    i += 1;
                    col += 1;
                }
                let raw = &src[start..i];
                let is_header_ver_pos = out.len() == 1 && out[0].kind == LexemeKind::Ident("lmnk");
                if raw.contains('.') {
                    if is_header_ver_pos {
                        let (major, minor) = parse_header_version(raw, span)?;
                        push_lexeme(
                            &mut out,
                            Lexeme {
                                kind: LexemeKind::Version(major, minor),
                                span,
                            },
                        )?;
                        continue;
                    }
                    return Err(SpecError::new(
                        SpecErrorKind::LexError,
                        span,
                        format!(
                            "floating-point literal `{raw}` is forbidden in structure-only .lmnk"
                        ),
                    ));
                }
                let parse_err = || {
                    SpecError::new(
                        SpecErrorKind::LexError,
                        span,
                        format!("invalid unsigned 32-bit integer literal `{raw}`"),
                    )
                };
                if let Some(hex_raw) = raw.strip_prefix("0x").or_else(|| raw.strip_prefix("0X")) {
                    if hex_raw.is_empty()
                        || hex_raw.starts_with('_')
                        || hex_raw.ends_with('_')
                        || hex_raw.contains("__")
                        || !hex_raw.bytes().all(|b| b.is_ascii_hexdigit() || b == b'_')
                    {
                        return Err(parse_err());
                    }
                    let cleaned: String = hex_raw.chars().filter(|&ch| ch != '_').collect();
                    let val = u32::from_str_radix(&cleaned, 16).map_err(|_| parse_err())?;
                    push_lexeme(
                        &mut out,
                        Lexeme {
                            kind: LexemeKind::Int(val),
                            span,
                        },
                    )?;
                } else if let Some(alpha_pos) = raw.bytes().position(|ch| ch.is_ascii_alphabetic())
                {
                    let num_part = &raw[..alpha_pos];
                    let unit_part = &raw[alpha_pos..];
                    if !unit_part.bytes().all(|ch| ch.is_ascii_alphabetic()) {
                        return Err(parse_err());
                    }
                    let val = parse_decimal_u32(num_part, span)?;
                    push_lexeme(
                        &mut out,
                        Lexeme {
                            kind: LexemeKind::Quantity(val, unit_part),
                            span,
                        },
                    )?;
                } else {
                    let val = parse_decimal_u32(raw, span)?;
                    push_lexeme(
                        &mut out,
                        Lexeme {
                            kind: LexemeKind::Int(val),
                            span,
                        },
                    )?;
                }
            }
            c if c.is_ascii_alphabetic() || c == b'_' => {
                let start = i;
                while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                    i += 1;
                    col += 1;
                }
                let ident = &src[start..i];
                if ident.len() > LMNK_SPEC_MAX_IDENT_LEN {
                    return Err(SpecError::new(
                        SpecErrorKind::LimitExceeded,
                        span,
                        format!(
                            "identifier `{ident}` exceeds max length {LMNK_SPEC_MAX_IDENT_LEN}"
                        ),
                    ));
                }
                push_lexeme(
                    &mut out,
                    Lexeme {
                        kind: LexemeKind::Ident(ident),
                        span,
                    },
                )?;
            }
            other => {
                return Err(SpecError::new(
                    SpecErrorKind::LexError,
                    span,
                    format!("unexpected character `{}` (0x{other:02X})", other as char),
                ));
            }
        }
    }
    Ok(out)
}

struct Parser<'a> {
    lexemes: Vec<Lexeme<'a>>,
    pos: usize,
}

impl<'a> Parser<'a> {
    fn new(lexemes: Vec<Lexeme<'a>>) -> Self {
        Self { lexemes, pos: 0 }
    }

    fn peek(&self) -> Option<&Lexeme<'a>> {
        self.lexemes.get(self.pos)
    }

    fn current_span(&self) -> Span {
        self.peek()
            .or_else(|| self.lexemes.last())
            .map_or(Span { line: 1, col: 1 }, |l| l.span)
    }

    fn next(&mut self) -> Result<Lexeme<'a>, SpecError> {
        let Some(lex) = self.lexemes.get(self.pos).cloned() else {
            return Err(SpecError::new(
                SpecErrorKind::SyntaxError,
                self.current_span(),
                "unexpected end of file",
            ));
        };
        self.pos += 1;
        Ok(lex)
    }

    fn expect_ident(&mut self) -> Result<(&'a str, Span), SpecError> {
        let lex = self.next()?;
        match lex.kind {
            LexemeKind::Ident(s) => Ok((s, lex.span)),
            _ => Err(SpecError::new(
                SpecErrorKind::SyntaxError,
                lex.span,
                "expected identifier",
            )),
        }
    }

    fn expect_str(&mut self) -> Result<(Cow<'a, str>, Span), SpecError> {
        let lex = self.next()?;
        match lex.kind {
            LexemeKind::Str(s) => Ok((s, lex.span)),
            _ => Err(SpecError::new(
                SpecErrorKind::SyntaxError,
                lex.span,
                "expected string literal",
            )),
        }
    }

    fn expect_int(&mut self) -> Result<(u32, Span), SpecError> {
        let lex = self.next()?;
        match lex.kind {
            LexemeKind::Int(v) => Ok((v, lex.span)),
            _ => Err(SpecError::new(
                SpecErrorKind::SyntaxError,
                lex.span,
                "expected unsigned integer literal",
            )),
        }
    }

    fn expect_cadence_seconds(&mut self) -> Result<u32, SpecError> {
        let lex = self.next()?;
        match lex.kind {
            LexemeKind::Quantity(val, unit) => {
                let mult = match unit {
                    "s" => 1u32,
                    "m" => 60u32,
                    "h" => 3_600u32,
                    "d" => 86_400u32,
                    other => {
                        return Err(SpecError::new(
                            SpecErrorKind::SyntaxError,
                            lex.span,
                            format!(
                                "unknown cadence unit `{other}`, expected `s`, `m`, `h`, or `d`"
                            ),
                        ));
                    }
                };
                val.checked_mul(mult).ok_or_else(|| {
                    SpecError::new(
                        SpecErrorKind::InvalidStructure,
                        lex.span,
                        format!("cadence `{val}{unit}` overflows u32 seconds"),
                    )
                })
            }
            LexemeKind::Int(_) => Err(SpecError::new(
                SpecErrorKind::SyntaxError,
                lex.span,
                "cadence requires an explicit unit suffix (`s`, `m`, `h`, or `d`)",
            )),
            _ => Err(SpecError::new(
                SpecErrorKind::SyntaxError,
                lex.span,
                "expected cadence duration (`<u32><s|m|h|d>`)",
            )),
        }
    }

    fn expect_bool(&mut self) -> Result<bool, SpecError> {
        let (ident, span) = self.expect_ident()?;
        match ident {
            "true" => Ok(true),
            "false" => Ok(false),
            other => Err(SpecError::new(
                SpecErrorKind::SyntaxError,
                span,
                format!("expected boolean `true` or `false`, found `{other}`"),
            )),
        }
    }

    fn expect_eq(&mut self) -> Result<(), SpecError> {
        let lex = self.next()?;
        if lex.kind == LexemeKind::Eq {
            Ok(())
        } else {
            Err(SpecError::new(
                SpecErrorKind::SyntaxError,
                lex.span,
                "expected `=`",
            ))
        }
    }

    fn expect_lbrace(&mut self) -> Result<(), SpecError> {
        let lex = self.next()?;
        if lex.kind == LexemeKind::LBrace {
            Ok(())
        } else {
            Err(SpecError::new(
                SpecErrorKind::SyntaxError,
                lex.span,
                "expected `{`",
            ))
        }
    }

    fn parse_pipe_idents(&mut self) -> Result<Vec<(&'a str, Span)>, SpecError> {
        let mut items = vec![self.expect_ident()?];
        while matches!(self.peek().map(|l| &l.kind), Some(LexemeKind::Pipe)) {
            let _ = self.next()?;
            items.push(self.expect_ident()?);
        }
        Ok(items)
    }

    fn parse_parent_decl(&mut self) -> Result<ParentDecl, SpecError> {
        let (space, _) = self.expect_ident()?;
        let port = if matches!(self.peek().map(|l| &l.kind), Some(LexemeKind::Colon)) {
            let _ = self.next()?;
            let lex = self.next()?;
            match lex.kind {
                LexemeKind::Ident(n) => Some(ParentPortRef::Named(n.to_string())),
                LexemeKind::Int(v) => {
                    let slot = u8::try_from(v).map_err(|_| {
                        SpecError::new(
                            SpecErrorKind::InvalidStructure,
                            lex.span,
                            "parent port slot out of u8 range",
                        )
                    })?;
                    Some(ParentPortRef::Slot(slot))
                }
                _ => {
                    return Err(SpecError::new(
                        SpecErrorKind::SyntaxError,
                        lex.span,
                        "expected port identifier or integer slot after `:` in `parents`",
                    ));
                }
            }
        } else {
            None
        };
        if matches!(self.peek().map(|l| &l.kind), Some(LexemeKind::Colon)) {
            let extra = self.next()?;
            return Err(SpecError::new(
                SpecErrorKind::SyntaxError,
                extra.span,
                "unexpected second `:` in `parents` binding",
            ));
        }
        Ok(ParentDecl {
            space: space.to_string(),
            port,
        })
    }

    fn parse_pipe_parents(&mut self) -> Result<Vec<ParentDecl>, SpecError> {
        let mut items = vec![self.parse_parent_decl()?];
        while matches!(self.peek().map(|l| &l.kind), Some(LexemeKind::Pipe)) {
            let _ = self.next()?;
            items.push(self.parse_parent_decl()?);
        }
        Ok(items)
    }

    fn parse_version_header(&mut self) -> Result<(), SpecError> {
        let Some(first) = self.peek().cloned() else {
            return Err(SpecError::new(
                SpecErrorKind::UnsupportedVersion,
                Span { line: 1, col: 1 },
                format!(
                    "missing required header `lmnk {LMNK_SPEC_VERSION_MAJOR}.{LMNK_SPEC_VERSION_MINOR}`"
                ),
            ));
        };
        if first.kind != LexemeKind::Ident("lmnk") {
            return Err(SpecError::new(
                SpecErrorKind::UnsupportedVersion,
                first.span,
                format!(
                    "missing required header `lmnk {LMNK_SPEC_VERSION_MAJOR}.{LMNK_SPEC_VERSION_MINOR}`"
                ),
            ));
        }
        let _ = self.next()?;
        let Some(ver_lex) = self.peek().cloned() else {
            return Err(SpecError::new(
                SpecErrorKind::UnsupportedVersion,
                first.span,
                format!(
                    "incomplete header: expected `lmnk {LMNK_SPEC_VERSION_MAJOR}.{LMNK_SPEC_VERSION_MINOR}`"
                ),
            ));
        };
        let _ = self.next()?;
        match ver_lex.kind {
            LexemeKind::Version(major, minor)
                if major == LMNK_SPEC_VERSION_MAJOR && minor == LMNK_SPEC_VERSION_MINOR =>
            {
                Ok(())
            }
            LexemeKind::Version(major, minor) => Err(SpecError::new(
                SpecErrorKind::UnsupportedVersion,
                ver_lex.span,
                format!(
                    "unsupported .lmnk version `{major}.{minor}`, expected `{}.{}`",
                    LMNK_SPEC_VERSION_MAJOR, LMNK_SPEC_VERSION_MINOR
                ),
            )),
            _ => Err(SpecError::new(
                SpecErrorKind::UnsupportedVersion,
                ver_lex.span,
                format!(
                    "malformed .lmnk version header, expected `lmnk {}.{}`",
                    LMNK_SPEC_VERSION_MAJOR, LMNK_SPEC_VERSION_MINOR
                ),
            )),
        }
    }

    fn parse_document(&mut self) -> Result<SpecDocument, SpecError> {
        self.parse_version_header()?;

        let mut resources = Vec::new();
        let mut spaces = Vec::new();

        while let Some(peek) = self.peek().cloned() {
            match peek.kind {
                LexemeKind::Ident("resource") => {
                    if resources.len() >= LMNK_SPEC_MAX_RESOURCES {
                        return Err(SpecError::new(
                            SpecErrorKind::LimitExceeded,
                            peek.span,
                            format!("resource count exceeds maximum {LMNK_SPEC_MAX_RESOURCES}"),
                        ));
                    }
                    resources.push(self.parse_resource()?);
                }
                LexemeKind::Ident("space") => {
                    self.parse_space(None, 0, &mut spaces)?;
                }
                _ => {
                    return Err(SpecError::new(
                        SpecErrorKind::SyntaxError,
                        peek.span,
                        "expected top-level `resource` or `space` declaration",
                    ));
                }
            }
        }

        Ok(SpecDocument { resources, spaces })
    }

    fn parse_resource(&mut self) -> Result<ResourceDecl, SpecError> {
        let (_, kw_span) = self.expect_ident()?;
        let (name, _) = self.expect_ident()?;
        self.expect_lbrace()?;

        let mut path: Option<String> = None;
        let mut digest: Option<SpecHash> = None;

        loop {
            let Some(peek) = self.peek().cloned() else {
                return Err(SpecError::new(
                    SpecErrorKind::SyntaxError,
                    kw_span,
                    "unterminated `resource` block",
                ));
            };
            if peek.kind == LexemeKind::RBrace {
                let _ = self.next()?;
                break;
            }
            let (key, kspan) = self.expect_ident()?;
            self.expect_eq()?;
            let (val, vspan) = self.expect_str()?;
            match key {
                "path" => {
                    if path.is_some() {
                        return Err(SpecError::new(
                            SpecErrorKind::SyntaxError,
                            kspan,
                            "duplicate `path` entry in resource block",
                        ));
                    }
                    path = Some(val.to_string());
                }
                "blake3" => {
                    if digest.is_some() {
                        return Err(SpecError::new(
                            SpecErrorKind::InvalidDigest,
                            kspan,
                            "resource must declare exactly one `blake3` digest",
                        ));
                    }
                    digest = Some(SpecHash::Blake3(val.to_ascii_lowercase()));
                }
                other => {
                    return Err(SpecError::new(
                        SpecErrorKind::SyntaxError,
                        vspan,
                        format!("unknown property `{other}` in resource block"),
                    ));
                }
            }
        }

        let path = path.ok_or_else(|| {
            SpecError::new(
                SpecErrorKind::InvalidStructure,
                kw_span,
                format!("resource `{name}` missing required `path` property"),
            )
        })?;
        let digest = digest.ok_or_else(|| {
            SpecError::new(
                SpecErrorKind::InvalidDigest,
                kw_span,
                format!("resource `{name}` missing required `blake3` digest"),
            )
        })?;

        Ok(ResourceDecl {
            name: name.to_string(),
            path,
            digest,
            span: kw_span,
        })
    }

    fn parse_space(
        &mut self,
        enclosing_parent: Option<&str>,
        depth: usize,
        out_spaces: &mut Vec<SpaceDecl>,
    ) -> Result<(), SpecError> {
        let (_, kw_span) = self.expect_ident()?;
        if depth >= LMNK_SPEC_MAX_NEST_DEPTH {
            return Err(SpecError::new(
                SpecErrorKind::LimitExceeded,
                kw_span,
                format!("space nesting depth exceeds maximum {LMNK_SPEC_MAX_NEST_DEPTH}"),
            ));
        }
        if out_spaces.len() >= LMNK_SPEC_MAX_SPACES {
            return Err(SpecError::new(
                SpecErrorKind::LimitExceeded,
                kw_span,
                format!("space count exceeds maximum {LMNK_SPEC_MAX_SPACES}"),
            ));
        }
        let (name, _) = self.expect_ident()?;
        self.expect_lbrace()?;

        let my_idx = out_spaces.len();
        let mut seen_scalar_keys: BTreeSet<&'a str> = BTreeSet::new();
        out_spaces.push(SpaceDecl {
            name: name.to_string(),
            parents: enclosing_parent
                .map(|p| {
                    vec![ParentDecl {
                        space: p.to_string(),
                        port: None,
                    }]
                })
                .unwrap_or_default(),
            required_parents: Vec::new(),
            domain: None,
            zone: SpecZone::Public,
            mode: SpecKernelMode::Strict,
            bypass: true,
            temporal: SpecTemporalKind::Temporal,
            cadence_sec: None,
            parent_decay_epochs: None,
            roles: Vec::new(),
            tags: Vec::new(),
            restricts: Vec::new(),
            state_path: None,
            sig_hint: None,
            observes: Vec::new(),
            uses: Vec::new(),
            ports: Vec::new(),
            lanes: Vec::new(),
            span: kw_span,
        });

        loop {
            let Some(peek) = self.peek().cloned() else {
                return Err(SpecError::new(
                    SpecErrorKind::SyntaxError,
                    kw_span,
                    format!("unterminated `space {name}` block"),
                ));
            };
            if peek.kind == LexemeKind::RBrace {
                let _ = self.next()?;
                break;
            }
            match peek.kind {
                LexemeKind::Ident("space") => {
                    self.parse_space(Some(name), depth + 1, out_spaces)?;
                }
                LexemeKind::Ident("port") => {
                    let port = self.parse_port()?;
                    if out_spaces[my_idx].ports.len() >= LMNK_SPEC_MAX_PORTS_PER_SPACE {
                        return Err(SpecError::new(
                            SpecErrorKind::LimitExceeded,
                            port.span,
                            format!(
                                "space `{name}` exceeds max {LMNK_SPEC_MAX_PORTS_PER_SPACE} ports"
                            ),
                        ));
                    }
                    out_spaces[my_idx].ports.push(port);
                }
                LexemeKind::Ident("lane") => {
                    let lane = self.parse_lane()?;
                    if out_spaces[my_idx].lanes.len() >= LMNK_SPEC_MAX_LANES_PER_SPACE {
                        return Err(SpecError::new(
                            SpecErrorKind::LimitExceeded,
                            lane.span,
                            format!(
                                "space `{name}` exceeds max {LMNK_SPEC_MAX_LANES_PER_SPACE} lanes"
                            ),
                        ));
                    }
                    out_spaces[my_idx].lanes.push(lane);
                }
                _ => {
                    let (key, kspan) = self.expect_ident()?;
                    self.expect_eq()?;
                    self.apply_space_property(
                        &mut out_spaces[my_idx],
                        key,
                        kspan,
                        enclosing_parent.is_some(),
                        &mut seen_scalar_keys,
                    )?;
                }
            }
        }
        Ok(())
    }

    fn apply_space_property(
        &mut self,
        sp: &mut SpaceDecl,
        key: &'a str,
        kspan: Span,
        has_enclosing_parent: bool,
        seen_scalar_keys: &mut BTreeSet<&'a str>,
    ) -> Result<(), SpecError> {
        const SCALAR_KEYS: &[&str] = &[
            "parents",
            "required_parents",
            "domain",
            "zone",
            "mode",
            "bypass",
            "temporal",
            "cadence",
            "parent_decay_epochs",
            "state",
            "sig_hint",
        ];
        if SCALAR_KEYS.contains(&key) && !seen_scalar_keys.insert(key) {
            return Err(SpecError::new(
                SpecErrorKind::SyntaxError,
                kspan,
                format!("duplicate `{key}` entry in space block"),
            ));
        }
        match key {
            "parents" => {
                if has_enclosing_parent {
                    return Err(SpecError::new(
                        SpecErrorKind::SyntaxError,
                        kspan,
                        "explicit `parents` property is forbidden inside nested space block",
                    ));
                }
                let items = self.parse_pipe_parents()?;
                if items.len() > LMNK_SPEC_MAX_PARENTS_PER_SPACE {
                    return Err(SpecError::new(
                        SpecErrorKind::LimitExceeded,
                        kspan,
                        format!(
                            "space `{}` declares {} parents (max {LMNK_SPEC_MAX_PARENTS_PER_SPACE})",
                            sp.name,
                            items.len()
                        ),
                    ));
                }
                sp.parents.extend(items);
            }
            "required_parents" => {
                let items = self.parse_pipe_idents()?;
                if items.len() > LMNK_SPEC_MAX_PARENTS_PER_SPACE {
                    return Err(SpecError::new(
                        SpecErrorKind::LimitExceeded,
                        kspan,
                        format!(
                            "space `{}` declares {} required_parents (max {LMNK_SPEC_MAX_PARENTS_PER_SPACE})",
                            sp.name,
                            items.len()
                        ),
                    ));
                }
                for (p, _) in items {
                    sp.required_parents.push(p.to_string());
                }
            }
            "domain" => {
                let (tok, span) = self.expect_ident()?;
                sp.domain = Some(parse_root_domain(tok, span)?);
            }
            "zone" => {
                let (tok, span) = self.expect_ident()?;
                sp.zone = parse_zone(tok, span)?;
            }
            "mode" => {
                let (tok, span) = self.expect_ident()?;
                sp.mode = parse_kernel_mode(tok, span)?;
            }
            "bypass" => {
                sp.bypass = self.expect_bool()?;
            }
            "temporal" => {
                let (tok, span) = self.expect_ident()?;
                sp.temporal = parse_temporal_kind(tok, span)?;
            }
            "cadence" => {
                sp.cadence_sec = Some(self.expect_cadence_seconds()?);
            }
            "parent_decay_epochs" => {
                let (v, _) = self.expect_int()?;
                sp.parent_decay_epochs = Some(v);
            }
            "role" => {
                for (tok, span) in self.parse_pipe_idents()? {
                    sp.roles.push(parse_role(tok, span)?);
                }
            }
            "tags" => {
                for (tok, span) in self.parse_pipe_idents()? {
                    sp.tags.push(parse_tag(tok, span)?);
                }
            }
            "restrict" => {
                for (tok, span) in self.parse_pipe_idents()? {
                    sp.restricts.push(parse_restrict(tok, span)?);
                }
            }
            "state" => {
                let (s, _) = self.expect_str()?;
                sp.state_path = Some(s.to_string());
            }
            "sig_hint" => {
                let (v, _) = self.expect_int()?;
                sp.sig_hint = Some(v);
            }
            "observes" => {
                for (target, _) in self.parse_pipe_idents()? {
                    sp.observes.push(target.to_string());
                }
            }
            "uses" => {
                for (r, _) in self.parse_pipe_idents()? {
                    sp.uses.push(r.to_string());
                }
            }
            other => {
                return Err(SpecError::new(
                    SpecErrorKind::SyntaxError,
                    kspan,
                    format!(
                        "unknown or disallowed property `{other}` in structure-only .lmnk 1.0 space"
                    ),
                ));
            }
        }
        Ok(())
    }

    fn parse_port(&mut self) -> Result<PortDecl, SpecError> {
        let (_, kw_span) = self.expect_ident()?;
        let (name, _) = self.expect_ident()?;
        self.expect_lbrace()?;
        let mut decl = PortDecl {
            name: name.to_string(),
            slot: None,
            roles: Vec::new(),
            tags: Vec::new(),
            restricts: Vec::new(),
            observes: None,
            span: kw_span,
        };
        let mut seen_scalar_keys: BTreeSet<&'a str> = BTreeSet::new();
        loop {
            let Some(peek) = self.peek().cloned() else {
                return Err(SpecError::new(
                    SpecErrorKind::SyntaxError,
                    kw_span,
                    format!("unterminated `port {name}` block"),
                ));
            };
            if peek.kind == LexemeKind::RBrace {
                let _ = self.next()?;
                break;
            }
            let (key, kspan) = self.expect_ident()?;
            self.expect_eq()?;
            if matches!(key, "slot" | "observes") && !seen_scalar_keys.insert(key) {
                return Err(SpecError::new(
                    SpecErrorKind::SyntaxError,
                    kspan,
                    format!("duplicate `{key}` entry in port block"),
                ));
            }
            match key {
                "slot" => {
                    let (v, span) = self.expect_int()?;
                    let slot = u8::try_from(v).map_err(|_| {
                        SpecError::new(SpecErrorKind::InvalidStructure, span, "port slot > 255")
                    })?;
                    decl.slot = Some(slot);
                }
                "role" => {
                    for (t, s) in self.parse_pipe_idents()? {
                        decl.roles.push(parse_role(t, s)?);
                    }
                }
                "tags" => {
                    for (t, s) in self.parse_pipe_idents()? {
                        decl.tags.push(parse_tag(t, s)?);
                    }
                }
                "restrict" => {
                    for (t, s) in self.parse_pipe_idents()? {
                        decl.restricts.push(parse_restrict(t, s)?);
                    }
                }
                "observes" => {
                    let (target, _) = self.expect_ident()?;
                    decl.observes = Some(target.to_string());
                }
                other => {
                    return Err(SpecError::new(
                        SpecErrorKind::SyntaxError,
                        kspan,
                        format!("unknown property `{other}` in port block"),
                    ));
                }
            }
        }
        Ok(decl)
    }

    fn parse_lane(&mut self) -> Result<LaneDecl, SpecError> {
        let (_, kw_span) = self.expect_ident()?;
        let (name, _) = self.expect_ident()?;
        self.expect_lbrace()?;
        let mut decl = LaneDecl {
            name: name.to_string(),
            ports: Vec::new(),
            required: Vec::new(),
            bypass_ok: false,
            egress_path: false,
            span: kw_span,
        };
        let mut seen_scalar_keys: BTreeSet<&'a str> = BTreeSet::new();
        loop {
            let Some(peek) = self.peek().cloned() else {
                return Err(SpecError::new(
                    SpecErrorKind::SyntaxError,
                    kw_span,
                    format!("unterminated `lane {name}` block"),
                ));
            };
            if peek.kind == LexemeKind::RBrace {
                let _ = self.next()?;
                break;
            }
            let (key, kspan) = self.expect_ident()?;
            self.expect_eq()?;
            if matches!(key, "bypass_ok" | "egress_path") && !seen_scalar_keys.insert(key) {
                return Err(SpecError::new(
                    SpecErrorKind::SyntaxError,
                    kspan,
                    format!("duplicate `{key}` entry in lane block"),
                ));
            }
            match key {
                "ports" => {
                    for (p, _) in self.parse_pipe_idents()? {
                        decl.ports.push(p.to_string());
                    }
                }
                "required" => {
                    for (p, _) in self.parse_pipe_idents()? {
                        decl.required.push(p.to_string());
                    }
                }
                "bypass_ok" => decl.bypass_ok = self.expect_bool()?,
                "egress_path" => decl.egress_path = self.expect_bool()?,
                other => {
                    return Err(SpecError::new(
                        SpecErrorKind::SyntaxError,
                        kspan,
                        format!("unknown property `{other}` in lane block"),
                    ));
                }
            }
        }
        Ok(decl)
    }
}

fn parse_zone(ident: &str, span: Span) -> Result<SpecZone, SpecError> {
    match ident {
        "public" => Ok(SpecZone::Public),
        "confined" => Ok(SpecZone::Confined),
        other => Err(SpecError::new(
            SpecErrorKind::SyntaxError,
            span,
            format!("unknown zone `{other}`, expected `public` or `confined`"),
        )),
    }
}

fn parse_kernel_mode(ident: &str, span: Span) -> Result<SpecKernelMode, SpecError> {
    match ident {
        "strict" => Ok(SpecKernelMode::Strict),
        "residual" => Ok(SpecKernelMode::Residual),
        other => Err(SpecError::new(
            SpecErrorKind::SyntaxError,
            span,
            format!("unknown mode `{other}`, expected `strict` or `residual`"),
        )),
    }
}

fn parse_temporal_kind(ident: &str, span: Span) -> Result<SpecTemporalKind, SpecError> {
    match ident {
        "temporal" => Ok(SpecTemporalKind::Temporal),
        "timeless" => Ok(SpecTemporalKind::Timeless),
        other => Err(SpecError::new(
            SpecErrorKind::SyntaxError,
            span,
            format!("unknown temporal kind `{other}`, expected `temporal` or `timeless`"),
        )),
    }
}

fn parse_root_domain(ident: &str, span: Span) -> Result<SpecRootDomain, SpecError> {
    match ident {
        "state" => Ok(SpecRootDomain::State),
        "contact" => Ok(SpecRootDomain::Contact),
        "trace" => Ok(SpecRootDomain::Trace),
        "verify" => Ok(SpecRootDomain::Verify),
        other => Err(SpecError::new(
            SpecErrorKind::SyntaxError,
            span,
            format!(
                "unknown root domain `{other}`, expected `state`, `contact`, `trace`, or `verify`"
            ),
        )),
    }
}

fn parse_role(ident: &str, span: Span) -> Result<SpecPortRole, SpecError> {
    match ident {
        "anchor" => Ok(SpecPortRole::Anchor),
        "subspace" => Ok(SpecPortRole::Subspace),
        "residual" => Ok(SpecPortRole::Residual),
        "temporal" => Ok(SpecPortRole::Temporal),
        "timeless" => Ok(SpecPortRole::Timeless),
        "topology_view" => Ok(SpecPortRole::TopologyView),
        other => Err(SpecError::new(
            SpecErrorKind::SyntaxError,
            span,
            format!("unknown port role `{other}`"),
        )),
    }
}

fn parse_tag(ident: &str, span: Span) -> Result<SpecPolicyTag, SpecError> {
    match ident {
        "secret" => Ok(SpecPolicyTag::Secret),
        "untrusted_in" => Ok(SpecPolicyTag::UntrustedIn),
        "egress_sink" => Ok(SpecPolicyTag::EgressSink),
        "destructive" => Ok(SpecPolicyTag::Destructive),
        "pinned_guard" => Ok(SpecPolicyTag::PinnedGuard),
        other => Err(SpecError::new(
            SpecErrorKind::SyntaxError,
            span,
            format!("unknown policy tag `{other}`"),
        )),
    }
}

fn parse_restrict(ident: &str, span: Span) -> Result<SpecRestrict, SpecError> {
    match ident {
        "no_egress" => Ok(SpecRestrict::NoEgress),
        "ephemeral" => Ok(SpecRestrict::Ephemeral),
        "pinned" => Ok(SpecRestrict::Pinned),
        other => Err(SpecError::new(
            SpecErrorKind::SyntaxError,
            span,
            format!("unknown restriction `{other}`"),
        )),
    }
}

/// Parses raw `.lmnk 1.0` source text into an unvalidated [`SpecDocument`].
///
/// # Errors
/// Returns [`SpecError`] on version header, lexical, syntax, or DoS limit violations.
pub fn parse_lmnk_raw(src: &str) -> Result<SpecDocument, SpecError> {
    let lexemes = lex(src)?;
    let mut parser = Parser::new(lexemes);
    parser.parse_document()
}
