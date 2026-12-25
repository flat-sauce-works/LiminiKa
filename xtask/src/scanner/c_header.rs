// name: xtask/src/scanner/c_header.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Unified zero-dependency C header (`#define` expression and `typedef struct`) parser shared by
//! `gates/c_header_parity.rs`, `gates/wire_audit.rs`, and `render/abi_manifest.rs`.

use std::collections::{BTreeMap, BTreeSet};

use crate::scanner::rust_lex::{
    iter_idents, read_ident, skip_balanced_delim, skip_ws, strip_comments_preserve_lines,
    strip_literals_preserve_lines,
};

#[derive(Debug, Clone, PartialEq, Eq)]
enum ExprTok {
    Num(i128),
    Ident(String),
    LParen,
    RParen,
    Or,
    And,
    Shl,
    Add,
    Sub,
    Mul,
}

fn parse_int_literal(lit: &str) -> Result<i128, String> {
    let clean: String = lit.chars().filter(|&c| c != '_').collect();
    let (radix, body) = if let Some(rest) = clean
        .strip_prefix("0x")
        .or_else(|| clean.strip_prefix("0X"))
    {
        (16, rest)
    } else if let Some(rest) = clean
        .strip_prefix("0b")
        .or_else(|| clean.strip_prefix("0B"))
    {
        (2, rest)
    } else {
        (10, clean.as_str())
    };
    i128::from_str_radix(body, radix).map_err(|e| format!("bad integer `{lit}`: {e}"))
}

fn tokenize_expr(raw: &str) -> Result<Vec<ExprTok>, String> {
    let cleaned = raw
        .replace("(lmnk_status_t)", " ")
        .replace(
            "u32::from_le_bytes(CONTAINER_SIGNATURE_BYTES)",
            "0x4B4E4D4C",
        )
        .replace("u8::MAX", "0xFF")
        .replace("u16::MAX", "0xFFFF")
        .replace("u32::MAX", "0xFFFFFFFF");
    let bytes = cleaned.as_bytes();
    let n = bytes.len();
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < n {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        match b {
            b'(' | b')' | b'|' | b'&' | b'+' | b'-' | b'*' => {
                out.push(match b {
                    b'(' => ExprTok::LParen,
                    b')' => ExprTok::RParen,
                    b'|' => ExprTok::Or,
                    b'&' => ExprTok::And,
                    b'+' => ExprTok::Add,
                    b'-' => ExprTok::Sub,
                    _ => ExprTok::Mul,
                });
                i += 1;
            }
            b'<' if i + 1 < n && bytes[i + 1] == b'<' => {
                out.push(ExprTok::Shl);
                i += 2;
            }
            _ if b.is_ascii_digit() => {
                let start = i;
                if b == b'0' && i + 1 < n && matches!(bytes[i + 1], b'x' | b'X' | b'b' | b'B') {
                    i += 2;
                    while i < n && (bytes[i].is_ascii_hexdigit() || bytes[i] == b'_') {
                        i += 1;
                    }
                } else {
                    while i < n && (bytes[i].is_ascii_digit() || bytes[i] == b'_') {
                        i += 1;
                    }
                }
                let num_part = &cleaned[start..i];
                while i < n && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                    i += 1;
                }
                out.push(ExprTok::Num(parse_int_literal(num_part)?));
            }
            _ if b.is_ascii_alphabetic() || b == b'_' => {
                let start = i;
                while i < n && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                    i += 1;
                }
                out.push(ExprTok::Ident(cleaned[start..i].to_string()));
            }
            _ => return Err(format!("unexpected token char `{}` in `{raw}`", b as char)),
        }
    }
    Ok(out)
}

struct ExprParser<'a> {
    toks: &'a [ExprTok],
    pos: usize,
    env: &'a BTreeMap<String, i128>,
}

impl<'a> ExprParser<'a> {
    fn parse_or(&mut self) -> Result<i128, String> {
        let mut lhs = self.parse_and()?;
        while self.toks.get(self.pos) == Some(&ExprTok::Or) {
            self.pos += 1;
            lhs |= self.parse_and()?;
        }
        Ok(lhs)
    }

    fn parse_and(&mut self) -> Result<i128, String> {
        let mut lhs = self.parse_shift()?;
        while self.toks.get(self.pos) == Some(&ExprTok::And) {
            self.pos += 1;
            lhs &= self.parse_shift()?;
        }
        Ok(lhs)
    }

    fn parse_shift(&mut self) -> Result<i128, String> {
        let mut lhs = self.parse_add()?;
        while self.toks.get(self.pos) == Some(&ExprTok::Shl) {
            self.pos += 1;
            let rhs = self.parse_add()?;
            lhs = lhs.checked_shl(rhs as u32).ok_or("shift overflow")?;
        }
        Ok(lhs)
    }

    fn parse_add(&mut self) -> Result<i128, String> {
        let mut lhs = self.parse_mul()?;
        loop {
            match self.toks.get(self.pos) {
                Some(ExprTok::Add) => {
                    self.pos += 1;
                    lhs += self.parse_mul()?;
                }
                Some(ExprTok::Sub) => {
                    self.pos += 1;
                    lhs -= self.parse_mul()?;
                }
                _ => break,
            }
        }
        Ok(lhs)
    }

    fn parse_mul(&mut self) -> Result<i128, String> {
        let mut lhs = self.parse_unary()?;
        while self.toks.get(self.pos) == Some(&ExprTok::Mul) {
            self.pos += 1;
            lhs *= self.parse_unary()?;
        }
        Ok(lhs)
    }

    fn parse_unary(&mut self) -> Result<i128, String> {
        match self.toks.get(self.pos) {
            Some(ExprTok::Sub) => {
                self.pos += 1;
                Ok(-self.parse_unary()?)
            }
            Some(ExprTok::LParen) => {
                self.pos += 1;
                let v = self.parse_or()?;
                if self.toks.get(self.pos) != Some(&ExprTok::RParen) {
                    return Err("missing closing `)`".to_string());
                }
                self.pos += 1;
                Ok(v)
            }
            Some(ExprTok::Num(n)) => {
                self.pos += 1;
                Ok(*n)
            }
            Some(ExprTok::Ident(name)) => {
                self.pos += 1;
                self.env
                    .get(name)
                    .copied()
                    .ok_or_else(|| format!("unresolved const `{name}`"))
            }
            other => Err(format!("unexpected token `{other:?}`")),
        }
    }
}

/// Evaluates an integer constant expression against resolved symbol map `env`.
pub fn eval_const_expr(raw: &str, env: &BTreeMap<String, i128>) -> Result<i128, String> {
    let toks = tokenize_expr(raw)?;
    if toks.is_empty() {
        return Err("empty expression".to_string());
    }
    let mut p = ExprParser {
        toks: &toks,
        pos: 0,
        env,
    };
    let v = p.parse_or()?;
    if p.pos != toks.len() {
        return Err(format!("trailing tokens in `{raw}`"));
    }
    Ok(v)
}

/// Joins backslash-continued lines and extracts raw `(macro_name, body)` pairs for non-function
/// `#define LMNK_*` directives.
pub fn extract_c_define_entries(header_text: &str) -> Vec<(String, String)> {
    let mut joined = Vec::new();
    let mut cur = String::new();
    for raw_line in header_text.lines() {
        let line = raw_line.trim_end_matches('\r');
        if let Some(stripped) = line.strip_suffix('\\') {
            cur.push_str(stripped);
            cur.push(' ');
        } else {
            cur.push_str(line);
            joined.push(std::mem::take(&mut cur));
        }
    }
    if !cur.is_empty() {
        joined.push(cur);
    }

    let mut out = Vec::new();
    for line in joined {
        let no_comment = strip_comments_preserve_lines(&line);
        let Some(after_def) = no_comment.trim().strip_prefix("#define") else {
            continue;
        };
        let mut parts = after_def.trim_start().splitn(2, char::is_whitespace);
        let Some(name) = parts.next() else {
            continue;
        };
        if !name.starts_with("LMNK_") || name.contains('(') {
            continue;
        }
        if let Some(body) = parts.next() {
            let trimmed = body.trim();
            if !trimmed.is_empty() {
                out.push((name.to_string(), trimmed.to_string()));
            }
        }
    }
    out
}

/// Parses numeric `#define LMNK_*` macros from `header_text` into a resolved `i128` map.
pub fn parse_c_header_defines(header_text: &str) -> Result<BTreeMap<String, i128>, Vec<String>> {
    let raw_defs: Vec<(String, String)> = extract_c_define_entries(header_text)
        .into_iter()
        .filter(|(_, body)| !body.starts_with('"'))
        .collect();
    let mut env = BTreeMap::new();
    for _pass in 0..8 {
        let mut progress = false;
        for (name, expr) in &raw_defs {
            if !env.contains_key(name)
                && let Ok(val) = eval_const_expr(expr, &env)
            {
                env.insert(name.clone(), val);
                progress = true;
            }
        }
        if !progress {
            break;
        }
    }
    let errors: Vec<String> = raw_defs
        .iter()
        .filter(|(name, _)| !env.contains_key(name))
        .map(|(name, expr)| {
            format!("C-header parity gate: failed to evaluate `#define {name} {expr}`")
        })
        .collect();
    if errors.is_empty() {
        Ok(env)
    } else {
        Err(errors)
    }
}

/// Extracts the quoted string value of `#define LMNK_ABI_VERSION_STRING "..."` from `header_text`.
pub fn parse_c_abi_version_string(header_text: &str) -> Option<String> {
    extract_c_define_entries(header_text)
        .into_iter()
        .find(|(name, _)| name == "LMNK_ABI_VERSION_STRING")
        .and_then(|(_, body)| {
            body.strip_prefix('"')
                .and_then(|s| s.strip_suffix('"'))
                .map(str::to_string)
        })
}

/// Collapses runs of ASCII whitespace into single spaces and trims ends.
pub fn collapse_ws(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut prev_ws = true;
    for ch in s.chars() {
        if ch.is_ascii_whitespace() {
            if !prev_ws {
                out.push(' ');
                prev_ws = true;
            }
        } else {
            out.push(ch);
            prev_ws = false;
        }
    }
    if out.ends_with(' ') {
        out.pop();
    }
    out
}

/// Normalizes a C type declaration string (`const T *` -> `const T*`).
pub fn normalize_c_type(raw: &str) -> String {
    collapse_ws(raw).replace(" *", "*").replace("* ", "*")
}

/// Splits a C declaration (`const lmnk_foo_t *bar`) into `(normalized_c_type, ident_name)`.
pub fn split_c_decl_type_and_name(decl: &str) -> Result<(String, String), String> {
    let trimmed = collapse_ws(decl);
    let bytes = trimmed.as_bytes();
    let mut end = bytes.len();
    while end > 0 && bytes[end - 1].is_ascii_whitespace() {
        end -= 1;
    }
    let mut start = end;
    while start > 0 && (bytes[start - 1].is_ascii_alphanumeric() || bytes[start - 1] == b'_') {
        start -= 1;
    }
    if start == end || start == 0 {
        return Err(format!("malformed C declaration `{decl}`"));
    }
    let name = trimmed[start..end].to_string();
    let c_type = normalize_c_type(&trimmed[..start]);
    if c_type.is_empty() {
        return Err(format!("empty C type in `{decl}`"));
    }
    Ok((c_type, name))
}

/// One parsed C struct field declaration (`c_type`, `name`, optional raw array dimension).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedCField {
    /// Field identifier.
    pub name: String,
    /// Normalized C type name (excluding array brackets).
    pub c_type: String,
    /// Optional raw array dimension expression inside `[...]`.
    pub array_expr: Option<String>,
}

/// One parsed C `typedef struct` extracted from `lmnk_types.h`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedCStruct {
    /// Typedef alias name (e.g. `lmnk_boundary_pulse_t`).
    pub alias: String,
    /// Ordered field declarations.
    pub field_decls: Vec<ParsedCField>,
    /// Ordered field names (convenience projection of `field_decls`).
    pub fields: Vec<String>,
    /// Referenced nested `lmnk_*_t` typedefs appearing in field types.
    pub referenced_types: BTreeSet<String>,
}

fn skip_align_macro(clean: &str, bytes: &[u8], mut p: usize) -> usize {
    if let Some((tok, after_tok)) = read_ident(clean, p)
        && tok.starts_with("LMNK_ALIGN_")
    {
        p = skip_ws(bytes, after_tok);
        if p < bytes.len() && bytes[p] == b'(' {
            while p < bytes.len() && bytes[p] != b')' {
                p += 1;
            }
            if p < bytes.len() {
                p += 1;
            }
        }
        p = skip_ws(bytes, p);
    }
    p
}

type ParsedCStructBody = (Vec<ParsedCField>, Vec<String>, BTreeSet<String>);

fn parse_c_struct_body(body: &str) -> ParsedCStructBody {
    let mut field_decls = Vec::new();
    let mut fields = Vec::new();
    let mut refs = BTreeSet::new();
    for raw_decl in body.split(';') {
        let mut s = raw_decl.trim();
        if s.is_empty() {
            continue;
        }
        if let Some(after) = s.strip_prefix("LMNK_ALIGN_MEMBER")
            && let Some(close) = after.find(')')
        {
            s = after[close + 1..].trim_start();
        }
        let (base_decl, array_expr) = if let Some(lbrack) = s.find('[') {
            let dim = s[lbrack + 1..]
                .find(']')
                .map(|r| s[lbrack + 1..lbrack + 1 + r].trim().to_string());
            (&s[..lbrack], dim)
        } else {
            (s, None)
        };
        if let Ok((c_type, name)) = split_c_decl_type_and_name(base_decl) {
            for (_, ty_tok) in iter_idents(&c_type) {
                if ty_tok.starts_with("lmnk_") && ty_tok.ends_with("_t") {
                    refs.insert(ty_tok.to_string());
                }
            }
            fields.push(name.clone());
            field_decls.push(ParsedCField {
                name,
                c_type,
                array_expr,
            });
        }
    }
    (field_decls, fields, refs)
}

/// Extracts all C `typedef struct` definitions (both inline and split tag+typedef) in header order.
pub fn parse_c_structs(header_text: &str) -> Vec<ParsedCStruct> {
    let clean = strip_literals_preserve_lines(&strip_comments_preserve_lines(header_text));
    let bytes = clean.as_bytes();
    let n = bytes.len();

    let mut tag_bodies: BTreeMap<String, ParsedCStructBody> = BTreeMap::new();
    let mut typedef_aliases: Vec<(String, String)> = Vec::new();
    let mut inline_structs: Vec<ParsedCStruct> = Vec::new();

    let mut i = 0usize;
    while i < n {
        let Some((ident, next)) = read_ident(&clean, i) else {
            i += 1;
            continue;
        };
        if ident == "typedef" {
            let p1 = skip_ws(bytes, next);
            if let Some((kw, after_kw)) = read_ident(&clean, p1)
                && kw == "struct"
            {
                let mut p = skip_align_macro(&clean, bytes, skip_ws(bytes, after_kw));
                let tag = if let Some((t, after_t)) = read_ident(&clean, p) {
                    p = skip_ws(bytes, after_t);
                    Some(t.to_string())
                } else {
                    None
                };
                if p < n && bytes[p] == b'{' {
                    let end = skip_balanced_delim(bytes, p, b'{', b'}');
                    let body = &clean[p + 1..end.saturating_sub(1)];
                    let after_brace = skip_ws(bytes, end);
                    if let Some((alias, after_alias)) = read_ident(&clean, after_brace) {
                        let (field_decls, fields, refs) = parse_c_struct_body(body);
                        inline_structs.push(ParsedCStruct {
                            alias: alias.to_string(),
                            field_decls,
                            fields,
                            referenced_types: refs,
                        });
                        i = after_alias;
                        continue;
                    }
                } else if let Some(tag_name) = tag
                    && let Some((alias, after_alias)) = read_ident(&clean, p)
                {
                    let semi = skip_ws(bytes, after_alias);
                    if semi < n && bytes[semi] == b';' {
                        typedef_aliases.push((tag_name, alias.to_string()));
                        i = semi + 1;
                        continue;
                    }
                }
            }
            i = next;
            continue;
        }
        if ident == "struct" {
            let p = skip_align_macro(&clean, bytes, skip_ws(bytes, next));
            if let Some((tag, after_tag)) = read_ident(&clean, p) {
                let bp = skip_ws(bytes, after_tag);
                if bp < n && bytes[bp] == b'{' {
                    let end = skip_balanced_delim(bytes, bp, b'{', b'}');
                    let body = &clean[bp + 1..end.saturating_sub(1)];
                    tag_bodies.insert(tag.to_string(), parse_c_struct_body(body));
                    i = end;
                    continue;
                }
            }
        }
        i = next;
    }

    let mut out = inline_structs;
    for (tag, alias) in typedef_aliases {
        if let Some((field_decls, fields, refs)) = tag_bodies.remove(&tag) {
            out.push(ParsedCStruct {
                alias,
                field_decls,
                fields,
                referenced_types: refs,
            });
        }
    }
    out
}
