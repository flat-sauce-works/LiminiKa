// name: xtask/src/gates/c_header_parity.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Mechanical Rust (`crates/{liminal,kernel,core,ffi}`) <-> C header
//! (`ffi/include/liminika/lmnk_types.h`) wire-constant parity verifier.
//!
//! Ensures every numeric `#define LMNK_*` macro and `LMNK_ABI_VERSION_STRING` in `lmnk_types.h`
//! matches its canonical Rust constant bit-for-bit without drifting across C-ABI `0x0000_0A00`.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use crate::scanner::{
    read_workspace_version, strip_comments_preserve_lines, strip_literals_preserve_lines,
};

/// Rust constant source files forming the wire-constant SSOT chain.
const RUST_WIRE_CONST_FILES: &[&str] = &[
    "substrate/abstraction/liminal/src/invariants.rs",
    "substrate/abstraction/kernel/src/invariants.rs",
    "substrate/abstraction/core/src/invariants.rs",
    "substrate/interpretation/ffi/src/types.rs",
];

/// Relative path to the public C-ABI types header.
pub const C_TYPES_HEADER_REL_PATH: &str = "ffi/include/liminika/lmnk_types.h";

/// Explicit 1:1 mapping from C `#define` macro names in `lmnk_types.h` to Rust `pub const` names
/// whenever the C macro differs from `LMNK_<RUST_NAME>`.
const EXPLICIT_C_TO_RUST_MAP: &[(&str, &str)] = &[
    ("LMNK_ABI_VERSION_MAJOR", "LMNK_ABI_VERSION_MAJOR"),
    ("LMNK_ABI_VERSION_MINOR", "LMNK_ABI_VERSION_MINOR"),
    ("LMNK_ABI_VERSION_PATCH", "LMNK_ABI_VERSION_PATCH"),
    ("LMNK_ABI_VERSION_HEX", "LMNK_ABI_VERSION_HEX"),
    ("LMNK_ABI_COMPAT_MASK", "LMNK_ABI_COMPAT_MASK"),
    ("LMNK_CAP_SWAR_BASELINE", "LMNK_CAP_SWAR_BASELINE"),
    ("LMNK_CAP_SIMD_AVX2", "LMNK_CAP_SIMD_AVX2"),
    ("LMNK_CAP_SIMD_NEON", "LMNK_CAP_SIMD_NEON"),
    ("LMNK_CAP_SIMD_WASM128", "LMNK_CAP_SIMD_WASM128"),
    ("LMNK_CAP_ZERO_ALLOC_CORE", "LMNK_CAP_ZERO_ALLOC_CORE"),
    ("LMNK_CAP_ZERO_FLOAT_KERNEL", "LMNK_CAP_ZERO_FLOAT_KERNEL"),
    ("LMNK_CAP_CONTAINER_V3_CRC32", "LMNK_CAP_CONTAINER_V3_CRC32"),
    ("LMNK_CAP_LACUNA_TABLE_64B", "LMNK_CAP_LACUNA_TABLE_64B"),
    ("LMNK_REJECT_ALLOW", "REJECT_CODE_ALLOW"),
    ("LMNK_REJECT_MASK_UNOBSERVED", "REJECT_CODE_MASK_UNOBSERVED"),
    ("LMNK_REJECT_VETO_UNDEFINED", "REJECT_CODE_VETO_UNDEFINED"),
    ("LMNK_OK", "LMNK_OK"),
    ("LMNK_ERR_INVALID_ARGUMENT", "LMNK_ERR_INVALID_ARGUMENT"),
    ("LMNK_ERR_BUFFER_TOO_SMALL", "LMNK_ERR_BUFFER_TOO_SMALL"),
    ("LMNK_ERR_PANIC_CAUGHT", "LMNK_ERR_PANIC_CAUGHT"),
    ("LMNK_ERR_NULL_POINTER", "LMNK_ERR_NULL_POINTER"),
    ("LMNK_ERR_INVALID_STATE", "LMNK_ERR_INVALID_STATE"),
    ("LMNK_ERR_VERSION_MISMATCH", "LMNK_ERR_VERSION_MISMATCH"),
    ("LMNK_ERR_ALIGNMENT", "LMNK_ERR_ALIGNMENT"),
    ("LMNK_ERR_CAPACITY_EXHAUSTED", "LMNK_ERR_CAPACITY_EXHAUSTED"),
    ("LMNK_ERR_NOT_FOUND", "LMNK_ERR_NOT_FOUND"),
    (
        "LMNK_ERR_CONTAINER_CORRUPTED",
        "LMNK_ERR_CONTAINER_CORRUPTED",
    ),
    ("LMNK_ERR_TOPOLOGY_INVALID", "LMNK_ERR_TOPOLOGY_INVALID"),
    (
        "LMNK_ERR_LOCAL_CONTAMINATION",
        "LMNK_ERR_LOCAL_CONTAMINATION",
    ),
    ("LMNK_ERR_STRUCT_SIZE", "LMNK_ERR_STRUCT_SIZE"),
    ("LMNK_TRACE_BANK_CAPACITY", "TRACE_BANK_CAPACITY"),
    ("LMNK_BOUND_BANK_MAX_AXES", "BOUND_BANK_MAX_AXES"),
    ("LMNK_LACUNA_UNOBSERVED", "LACUNA_CODE_UNOBSERVED"),
    ("LMNK_LACUNA_INTERIOR", "LACUNA_CODE_INTERIOR"),
    ("LMNK_LACUNA_EXTERIOR", "LACUNA_CODE_EXTERIOR"),
    ("LMNK_LACUNA_UNDEFINED", "LACUNA_CODE_UNDEFINED"),
    ("LMNK_CLEARANCE_NONE", "CLEARANCE_CODE_NONE"),
    ("LMNK_CLEARANCE_OBSERVED", "CLEARANCE_CODE_OBSERVED"),
    ("LMNK_CLEARANCE_ACTION", "CLEARANCE_CODE_ACTION"),
    ("LMNK_CLEARANCE_COMMIT", "CLEARANCE_CODE_COMMIT"),
    (
        "LMNK_POLICY_TAG_TAINTED_EGRESS_TRIAD",
        "POLICY_TAG_TAINTED_EGRESS_TRIAD_MASK",
    ),
    (
        "LMNK_DECISION_FLAG_EARLY_NOMINAL_RETURN",
        "LMNK_DECISION_FLAG_EARLY_NOMINAL_RETURN",
    ),
    (
        "LMNK_DECISION_FLAG_TURN_TAINT_VETOED",
        "LMNK_DECISION_FLAG_TURN_TAINT_VETOED",
    ),
    (
        "LMNK_DECISION_FLAG_BYPASS_OK",
        "LMNK_DECISION_FLAG_BYPASS_OK",
    ),
    ("LMNK_TRACE_OP_INIT", "LMNK_TRACE_OP_INIT"),
    ("LMNK_TRACE_OP_DEPOSIT", "LMNK_TRACE_OP_DEPOSIT"),
    ("LMNK_TRACE_OP_RECALL", "LMNK_TRACE_OP_RECALL"),
    ("LMNK_TRACE_OP_DECAY", "LMNK_TRACE_OP_DECAY"),
    ("LMNK_BOUND_OP_INIT", "LMNK_BOUND_OP_INIT"),
    ("LMNK_BOUND_OP_OBSERVE", "LMNK_BOUND_OP_OBSERVE"),
    ("LMNK_CONTAINER_SIGNATURE", "CONTAINER_SIGNATURE"),
    ("LMNK_CONTAINER_FORMAT_VERSION", "CONTAINER_FORMAT_VERSION"),
    ("LMNK_SECTION_TRACE_BANK", "SECTION_KIND_TRACE_BANK"),
    ("LMNK_SECTION_BOUND_BANK", "SECTION_KIND_BOUND_BANK"),
    ("LMNK_SECTION_KERNEL_STATE", "SECTION_KIND_KERNEL_STATE"),
    ("LMNK_SECTION_CONTENT_HASH", "SECTION_KIND_CONTENT_HASH"),
    ("LMNK_SECTION_SIGNATURE", "SECTION_KIND_SIGNATURE"),
    ("LMNK_SECTION_BLAKE3_DIGEST", "SECTION_KIND_BLAKE3_DIGEST"),
];

#[derive(Debug, Clone, PartialEq, Eq)]
enum Tok {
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

fn tokenize_expr(raw: &str) -> Result<Vec<Tok>, String> {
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
        if b == b'(' {
            out.push(Tok::LParen);
            i += 1;
        } else if b == b')' {
            out.push(Tok::RParen);
            i += 1;
        } else if b == b'|' {
            out.push(Tok::Or);
            i += 1;
        } else if b == b'&' {
            out.push(Tok::And);
            i += 1;
        } else if b == b'+' {
            out.push(Tok::Add);
            i += 1;
        } else if b == b'-' {
            out.push(Tok::Sub);
            i += 1;
        } else if b == b'*' {
            out.push(Tok::Mul);
            i += 1;
        } else if b == b'<' && i + 1 < n && bytes[i + 1] == b'<' {
            out.push(Tok::Shl);
            i += 2;
        } else if b.is_ascii_digit() {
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
            let val = parse_int_literal(num_part)?;
            out.push(Tok::Num(val));
        } else if b.is_ascii_alphabetic() || b == b'_' {
            let start = i;
            while i < n && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            out.push(Tok::Ident(cleaned[start..i].to_string()));
        } else {
            return Err(format!("unexpected token char `{}` in `{raw}`", b as char));
        }
    }
    Ok(out)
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

struct Parser<'a> {
    toks: &'a [Tok],
    pos: usize,
    env: &'a BTreeMap<String, i128>,
}

impl<'a> Parser<'a> {
    fn parse_or(&mut self) -> Result<i128, String> {
        let mut lhs = self.parse_and()?;
        while self.toks.get(self.pos) == Some(&Tok::Or) {
            self.pos += 1;
            lhs |= self.parse_and()?;
        }
        Ok(lhs)
    }

    fn parse_and(&mut self) -> Result<i128, String> {
        let mut lhs = self.parse_shift()?;
        while self.toks.get(self.pos) == Some(&Tok::And) {
            self.pos += 1;
            lhs &= self.parse_shift()?;
        }
        Ok(lhs)
    }

    fn parse_shift(&mut self) -> Result<i128, String> {
        let mut lhs = self.parse_add()?;
        while self.toks.get(self.pos) == Some(&Tok::Shl) {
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
                Some(Tok::Add) => {
                    self.pos += 1;
                    lhs += self.parse_mul()?;
                }
                Some(Tok::Sub) => {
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
        while self.toks.get(self.pos) == Some(&Tok::Mul) {
            self.pos += 1;
            lhs *= self.parse_unary()?;
        }
        Ok(lhs)
    }

    fn parse_unary(&mut self) -> Result<i128, String> {
        match self.toks.get(self.pos) {
            Some(Tok::Sub) => {
                self.pos += 1;
                Ok(-self.parse_unary()?)
            }
            Some(Tok::LParen) => {
                self.pos += 1;
                let v = self.parse_or()?;
                if self.toks.get(self.pos) != Some(&Tok::RParen) {
                    return Err("missing closing `)`".to_string());
                }
                self.pos += 1;
                Ok(v)
            }
            Some(Tok::Num(n)) => {
                self.pos += 1;
                Ok(*n)
            }
            Some(Tok::Ident(name)) => {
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

fn eval_const_expr(raw: &str, env: &BTreeMap<String, i128>) -> Result<i128, String> {
    let toks = tokenize_expr(raw)?;
    if toks.is_empty() {
        return Err("empty expression".to_string());
    }
    let mut p = Parser {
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

/// Parses `pub const <NAME>: <TY> = <EXPR>;` items from Rust sources into a deterministic value map.
pub fn parse_rust_wire_consts(sources: &[&str]) -> BTreeMap<String, i128> {
    let mut raw_defs: Vec<(String, String)> = Vec::new();
    for &src in sources {
        let clean = strip_literals_preserve_lines(&strip_comments_preserve_lines(src));
        let mut rest = clean.as_str();
        while let Some(pos) = rest.find("pub const ") {
            let after = &rest[pos + "pub const ".len()..];
            if after.starts_with("fn ") {
                rest = after;
                continue;
            }
            let Some(semi) = after.find(';') else {
                break;
            };
            let stmt = &after[..semi];
            if let Some((lhs, rhs)) = stmt.split_once('=')
                && let Some((name, _ty)) = lhs.split_once(':')
            {
                let name = name.trim();
                if !name.is_empty() && name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
                {
                    raw_defs.push((name.to_string(), rhs.trim().to_string()));
                }
            }
            rest = &after[semi + 1..];
        }
    }

    let mut env = BTreeMap::new();
    for _pass in 0..8 {
        let mut progress = false;
        for (name, expr) in &raw_defs {
            if env.contains_key(name) {
                continue;
            }
            if let Ok(val) = eval_const_expr(expr, &env) {
                env.insert(name.clone(), val);
                progress = true;
            }
        }
        if !progress {
            break;
        }
    }
    env
}

/// Parses numeric `#define LMNK_*` macros from `lmnk_types.h` (joining backslash continuations and
/// stripping C comments).
pub fn parse_c_header_defines(header_text: &str) -> Result<BTreeMap<String, i128>, Vec<String>> {
    let mut joined_lines: Vec<String> = Vec::new();
    let mut current = String::new();
    for raw_line in header_text.lines() {
        let line = raw_line.trim_end_matches('\r');
        if let Some(stripped) = line.strip_suffix('\\') {
            current.push_str(stripped);
            current.push(' ');
        } else {
            current.push_str(line);
            joined_lines.push(std::mem::take(&mut current));
        }
    }
    if !current.is_empty() {
        joined_lines.push(current);
    }

    let mut raw_defs: Vec<(String, String)> = Vec::new();
    for line in joined_lines {
        let no_comment = strip_comments_preserve_lines(&line);
        let trimmed = no_comment.trim();
        let Some(after_def) = trimmed.strip_prefix("#define") else {
            continue;
        };
        let rest = after_def.trim_start();
        let mut parts = rest.splitn(2, char::is_whitespace);
        let Some(name) = parts.next() else {
            continue;
        };
        if !name.starts_with("LMNK_") || name.contains('(') {
            continue;
        }
        let Some(body) = parts.next() else {
            continue;
        };
        let body = body.trim();
        if body.is_empty() || body.starts_with('"') {
            continue;
        }
        raw_defs.push((name.to_string(), body.to_string()));
    }

    let mut env = BTreeMap::new();
    let mut errors = Vec::new();
    for _pass in 0..8 {
        let mut progress = false;
        for (name, expr) in &raw_defs {
            if env.contains_key(name) {
                continue;
            }
            if let Ok(val) = eval_const_expr(expr, &env) {
                env.insert(name.clone(), val);
                progress = true;
            }
        }
        if !progress {
            break;
        }
    }
    for (name, expr) in &raw_defs {
        if !env.contains_key(name) {
            errors.push(format!(
                "C-header parity gate: failed to evaluate `#define {name} {expr}`"
            ));
        }
    }
    if errors.is_empty() {
        Ok(env)
    } else {
        Err(errors)
    }
}

/// Extracts the quoted string value of `#define LMNK_ABI_VERSION_STRING "..."` from `lmnk_types.h`.
pub fn parse_c_abi_version_string(header_text: &str) -> Option<String> {
    for raw_line in header_text.lines() {
        let no_comment = strip_comments_preserve_lines(raw_line);
        let trimmed = no_comment.trim();
        let Some(after_def) = trimmed.strip_prefix("#define") else {
            continue;
        };
        let rest = after_def.trim_start();
        let Some(after_name) = rest.strip_prefix("LMNK_ABI_VERSION_STRING") else {
            continue;
        };
        let body = after_name.trim();
        if let Some(inner) = body.strip_prefix('"').and_then(|s| s.strip_suffix('"')) {
            return Some(inner.to_string());
        }
    }
    None
}

/// Compares all numeric `#define LMNK_*` macros and `LMNK_ABI_VERSION_STRING` parsed from
/// `header_text` against `rust_consts`.
pub fn audit_c_header_against_rust_consts(
    header_text: &str,
    rust_consts: &BTreeMap<String, i128>,
) -> Vec<String> {
    let c_consts = match parse_c_header_defines(header_text) {
        Ok(map) => map,
        Err(errs) => return errs,
    };
    if c_consts.is_empty() {
        return vec![format!(
            "C-header parity gate: zero numeric `#define LMNK_*` macros parsed from \
             {C_TYPES_HEADER_REL_PATH}"
        )];
    }

    let explicit_map: BTreeMap<&str, &str> = EXPLICIT_C_TO_RUST_MAP.iter().copied().collect();
    let mut violations = Vec::new();

    if let (Some(&maj), Some(&min), Some(&pat)) = (
        rust_consts.get("LMNK_ABI_VERSION_MAJOR"),
        rust_consts.get("LMNK_ABI_VERSION_MINOR"),
        rust_consts.get("LMNK_ABI_VERSION_PATCH"),
    ) {
        let expected_ver = format!("{maj}.{min}.{pat}");
        match parse_c_abi_version_string(header_text) {
            Some(c_ver) if c_ver == expected_ver => {}
            Some(c_ver) => violations.push(format!(
                "C-header parity gate: `LMNK_ABI_VERSION_STRING` (\"{c_ver}\") disagrees with \
                 Rust version \"{expected_ver}\""
            )),
            None => violations.push(format!(
                "C-header parity gate: missing `#define LMNK_ABI_VERSION_STRING \"{expected_ver}\"` \
                 in {C_TYPES_HEADER_REL_PATH}"
            )),
        }
    } else {
        violations.push(
            "C-header parity gate: missing Rust LMNK_ABI_VERSION_MAJOR/MINOR/PATCH constants"
                .to_string(),
        );
    }

    for (c_name, &c_val) in &c_consts {
        if c_name == "LMNK_ABI_COMPAT_VERSION_HEX" {
            let expected = rust_consts
                .get("LMNK_ABI_VERSION_HEX")
                .copied()
                .zip(rust_consts.get("LMNK_ABI_COMPAT_MASK").copied());
            if let Some((ver, mask)) = expected {
                if c_val != (ver & mask) {
                    violations.push(format!(
                        "C-header parity gate: `{c_name}` = 0x{c_val:X} != Rust (0x{:X})",
                        ver & mask
                    ));
                }
            } else {
                violations.push(
                    "C-header parity gate: missing Rust ABI version/mask constants".to_string(),
                );
            }
            continue;
        }

        let rust_name = explicit_map
            .get(c_name.as_str())
            .copied()
            .unwrap_or_else(|| c_name.strip_prefix("LMNK_").unwrap_or(c_name.as_str()));

        let Some(&rust_val) = rust_consts.get(rust_name) else {
            violations.push(format!(
                "C-header parity gate: `{c_name}` (={c_val}) has no matching Rust constant \
                 `{rust_name}`"
            ));
            continue;
        };
        if c_val != rust_val {
            violations.push(format!(
                "C-header parity gate: `{c_name}` ({c_val} / 0x{c_val:X}) disagrees with Rust \
                 `{rust_name}` ({rust_val} / 0x{rust_val:X})"
            ));
        }
    }

    violations
}

/// Parses `project(LiminiKa VERSION <X.Y.Z> ...)` from `ffi/CMakeLists.txt`.
pub fn parse_cmake_project_version(cmake_text: &str) -> Option<String> {
    for raw_line in cmake_text.lines() {
        let line = raw_line.split('#').next().unwrap_or("").trim();
        let Some(rest) = line.strip_prefix("project(") else {
            continue;
        };
        let tokens: Vec<&str> = rest.trim_end_matches(')').split_whitespace().collect();
        for pair in tokens.windows(2) {
            if pair[0] == "VERSION" {
                return Some(pair[1].trim_end_matches(')').to_string());
            }
        }
    }
    None
}

/// Mirrors `.github/workflows/ci.yml`'s `Cargo.toml == ffi/CMakeLists.txt == lmnk_types.h`
/// version parity and `lmnk_abi.h` include invariant.
pub fn audit_workspace_cmake_c_version_parity(
    workspace_ver: &str,
    cmake_text: &str,
    header_text: &str,
    abi_header_text: &str,
) -> Vec<String> {
    let mut violations = Vec::new();
    match parse_cmake_project_version(cmake_text) {
        Some(cmake_ver) if cmake_ver == workspace_ver => {}
        Some(cmake_ver) => violations.push(format!(
            "Version parity gate: `ffi/CMakeLists.txt` project VERSION (\"{cmake_ver}\") \
             disagrees with root Cargo.toml workspace version (\"{workspace_ver}\")"
        )),
        None => violations.push(
            "Version parity gate: missing `project(LiminiKa VERSION ...)` in `ffi/CMakeLists.txt`"
                .to_string(),
        ),
    }
    match parse_c_abi_version_string(header_text) {
        Some(c_ver) if c_ver == workspace_ver => {}
        Some(c_ver) => violations.push(format!(
            "Version parity gate: `{C_TYPES_HEADER_REL_PATH}` `LMNK_ABI_VERSION_STRING` \
             (\"{c_ver}\") disagrees with root Cargo.toml workspace version (\"{workspace_ver}\")"
        )),
        None => violations.push(format!(
            "Version parity gate: missing `LMNK_ABI_VERSION_STRING` in `{C_TYPES_HEADER_REL_PATH}`"
        )),
    }
    if !abi_header_text.contains("#include \"lmnk_types.h\"") {
        violations.push(
            "Version parity gate: `ffi/include/liminika/lmnk_abi.h` must `#include \"lmnk_types.h\"`"
                .to_string(),
        );
    }
    violations
}

/// Runs the mechanical Rust <-> `ffi/include/liminika/lmnk_types.h` constant parity check and
/// workspace <-> CMake <-> C-header version parity mirror.
pub fn check_c_header_constant_parity(repo_root: &Path) -> Vec<String> {
    let mut owned_sources = Vec::with_capacity(RUST_WIRE_CONST_FILES.len());
    for &rel in RUST_WIRE_CONST_FILES {
        let full = repo_root.join(rel);
        match fs::read_to_string(&full) {
            Ok(s) => owned_sources.push(s),
            Err(e) => {
                return vec![format!("C-header parity gate: failed to read `{rel}`: {e}")];
            }
        }
    }
    let refs: Vec<&str> = owned_sources.iter().map(String::as_str).collect();
    let rust_consts = parse_rust_wire_consts(&refs);

    let header_path = repo_root.join(C_TYPES_HEADER_REL_PATH);
    let header_text = match fs::read_to_string(&header_path) {
        Ok(s) => s,
        Err(e) => {
            return vec![format!(
                "C-header parity gate: failed to read `{C_TYPES_HEADER_REL_PATH}`: {e}"
            )];
        }
    };
    let mut violations = audit_c_header_against_rust_consts(&header_text, &rust_consts);

    // Also verify `crates/ffi/src/lib.rs` `ABI_VERSION_CSTR` matches `MAJOR.MINOR.PATCH`.
    if let (Some(&maj), Some(&min), Some(&pat)) = (
        rust_consts.get("LMNK_ABI_VERSION_MAJOR"),
        rust_consts.get("LMNK_ABI_VERSION_MINOR"),
        rust_consts.get("LMNK_ABI_VERSION_PATCH"),
    ) {
        let expected_cstr = format!("c\"{maj}.{min}.{pat}\"");
        match fs::read_to_string(repo_root.join("substrate/interpretation/ffi/src/lib.rs")) {
            Ok(lib_src) => {
                if !lib_src.contains(&expected_cstr) {
                    violations.push(format!(
                        "C-header parity gate: `substrate/interpretation/ffi/src/lib.rs` missing \
                         `{expected_cstr}` matching LMNK_ABI_VERSION_MAJOR/MINOR/PATCH"
                    ));
                }
            }
            Err(e) => violations.push(format!(
                "C-header parity gate: failed to read `substrate/interpretation/ffi/src/lib.rs`: {e}"
            )),
        }
    }

    // Mirror `.github/workflows/ci.yml` workspace Cargo.toml == ffi/CMakeLists.txt == lmnk_types.h
    // version string parity and `lmnk_abi.h` include invariant.
    let workspace_ver = read_workspace_version(repo_root);
    let cmake_text = match fs::read_to_string(repo_root.join("ffi/CMakeLists.txt")) {
        Ok(s) => s,
        Err(e) => {
            violations.push(format!(
                "Version parity gate: failed to read `ffi/CMakeLists.txt`: {e}"
            ));
            return violations;
        }
    };
    let abi_header_text =
        match fs::read_to_string(repo_root.join("ffi/include/liminika/lmnk_abi.h")) {
            Ok(s) => s,
            Err(e) => {
                violations.push(format!(
                    "Version parity gate: failed to read `ffi/include/liminika/lmnk_abi.h`: {e}"
                ));
                return violations;
            }
        };
    violations.extend(audit_workspace_cmake_c_version_parity(
        &workspace_ver,
        &cmake_text,
        &header_text,
        &abi_header_text,
    ));

    match fs::read_to_string(repo_root.join("ffi/include/liminika/liminika.h")) {
        Ok(umbrella) => {
            if !umbrella.contains("#include \"lmnk_abi.h\"") {
                violations.push(
                    "Version parity gate: `ffi/include/liminika/liminika.h` must `#include \"lmnk_abi.h\"`"
                        .to_string(),
                );
            }
        }
        Err(e) => violations.push(format!(
            "Version parity gate: failed to read umbrella header `ffi/include/liminika/liminika.h`: {e}"
        )),
    }

    violations
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn live_c_header_matches_rust_wire_consts_1_to_1_and_catches_drift() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .expect("workspace root");
        let hits = check_c_header_constant_parity(root);
        assert!(
            hits.is_empty(),
            "live C header vs Rust constant mismatch: {hits:?}"
        );

        let header = fs::read_to_string(root.join(C_TYPES_HEADER_REL_PATH)).expect("read header");
        let parsed_c = parse_c_header_defines(&header).expect("parse header defines");
        assert!(
            parsed_c.len() >= 100,
            "expected >= 100 audited C macros, got {}",
            parsed_c.len()
        );

        // Positive control: mutating a single constant in header text must fail immediately.
        let drifted = header.replace("#define LMNK_MAX_PORTS 16U", "#define LMNK_MAX_PORTS 32U");
        let rust_sources: Vec<String> = RUST_WIRE_CONST_FILES
            .iter()
            .map(|rel| fs::read_to_string(root.join(rel)).expect("read rust const file"))
            .collect();
        let refs: Vec<&str> = rust_sources.iter().map(String::as_str).collect();
        let rust_consts = parse_rust_wire_consts(&refs);
        let drift_hits = audit_c_header_against_rust_consts(&drifted, &rust_consts);
        assert!(
            drift_hits
                .iter()
                .any(|v| v.contains("LMNK_MAX_PORTS") && v.contains("32")),
            "expected drift violation on LMNK_MAX_PORTS, got: {drift_hits:?}"
        );
        // Positive control 2: mutating `LMNK_ABI_VERSION_STRING` must also fail closed.
        let drifted_ver = header.replace(
            "#define LMNK_ABI_VERSION_STRING \"0.10.0\"",
            "#define LMNK_ABI_VERSION_STRING \"0.8.0\"",
        );
        let ver_hits = audit_c_header_against_rust_consts(&drifted_ver, &rust_consts);
        assert!(
            ver_hits
                .iter()
                .any(|v| v.contains("LMNK_ABI_VERSION_STRING") && v.contains("0.8.0")),
            "expected drift violation on LMNK_ABI_VERSION_STRING, got: {ver_hits:?}"
        );

        // Positive control 3: workspace <-> CMake <-> C-header version parity mirror catches drift.
        let cmake = fs::read_to_string(root.join("ffi/CMakeLists.txt")).expect("read cmake");
        let abi_h =
            fs::read_to_string(root.join("ffi/include/liminika/lmnk_abi.h")).expect("read abi h");
        let ws_ver = read_workspace_version(root);
        assert!(
            audit_workspace_cmake_c_version_parity(&ws_ver, &cmake, &header, &abi_h).is_empty()
        );
        let drifted_cmake = cmake.replace("VERSION 0.10.0", "VERSION 0.8.0");
        let cmake_hits =
            audit_workspace_cmake_c_version_parity(&ws_ver, &drifted_cmake, &header, &abi_h);
        assert!(
            cmake_hits
                .iter()
                .any(|v| v.contains("ffi/CMakeLists.txt") && v.contains("0.8.0")),
            "expected CMake version drift catch, got: {cmake_hits:?}"
        );
        let drifted_abi = abi_h.replace("#include \"lmnk_types.h\"", "");
        let abi_hits =
            audit_workspace_cmake_c_version_parity(&ws_ver, &cmake, &header, &drifted_abi);
        assert!(
            abi_hits.iter().any(|v| v.contains("lmnk_abi.h")),
            "expected missing lmnk_types.h include catch, got: {abi_hits:?}"
        );
    }
}
