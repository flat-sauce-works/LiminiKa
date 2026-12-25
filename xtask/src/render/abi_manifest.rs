// name: xtask/src/render/abi_manifest.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Single-SSOT machine-readable C-ABI contract IR renderer and freshness gate for
//! `ffi/abi_manifest.json`.
//!
//! Derives every version constant, capability flag, 4-band status code, exported function
//! signature, and 36-POD layout (`sizeof`/`alignof`/`offsetof`) strictly from the canonical C
//! headers (`ffi/include/liminika/lmnk_types.h`, `ffi/include/liminika/lmnk_abi.h`), the C++20
//! compile-time layout proof suite (`ffi/tests/test_c_abi_smoke.cpp`), and
//! [`crate::envelope::MONITORED_WIRE_PODS`] without duplicating any manual layout table.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use crate::envelope::{
    ABI_MANIFEST_REL_PATH, C_ABI_HEADER_REL_PATH, C_ABI_SMOKE_TEST_REL_PATH,
    C_TYPES_HEADER_REL_PATH, MONITORED_WIRE_PODS, PodDirection,
};
use crate::scanner::{
    JsonValue, ParsedRustFile, PrefixMinSizeExpr, extract_prefix_pod_min_sizes, parse_json,
    strip_comments_preserve_lines,
};

const FFI_TYPES_RS_REL_PATH: &str = "substrate/interpretation/ffi/src/types.rs";

#[derive(Debug, Clone)]
struct CapFlagEntry {
    name: String,
    bit: u32,
    mask: u64,
}

#[derive(Debug, Clone)]
struct StatusEntry {
    name: String,
    code: i32,
    band: &'static str,
}

#[derive(Debug, Clone)]
struct ParsedDefines {
    abi_version_string: String,
    nums: BTreeMap<String, i64>,
    caps: Vec<CapFlagEntry>,
    statuses: Vec<StatusEntry>,
}

#[derive(Debug, Clone)]
struct CFieldDecl {
    name: String,
    c_type: String,
    array_len: Option<u32>,
}

#[derive(Debug, Clone)]
struct CStructDecl {
    alias: String,
    fields: Vec<CFieldDecl>,
}

#[derive(Debug, Clone)]
struct CFnParam {
    name: String,
    c_type: String,
}

#[derive(Debug, Clone)]
struct CFnDecl {
    name: String,
    return_type: String,
    params: Vec<CFnParam>,
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn collapse_ws(s: &str) -> String {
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

fn normalize_c_type(raw: &str) -> String {
    let collapsed = collapse_ws(raw);
    collapsed.replace(" *", "*").replace("* ", "*")
}

fn status_band_for_code(code: i32) -> Result<&'static str, String> {
    match code {
        0 => Ok("ok"),
        -9..=-1 => Ok("call_boundary"),
        -19..=-10 => Ok("domain_state"),
        -29..=-20 => Ok("wire_container"),
        -39..=-30 => Ok("confinement_security"),
        other => Err(format!(
            "ABI manifest: status code `{other}` falls outside the 4 canonical bands"
        )),
    }
}

fn parse_c_int_atom(raw: &str) -> Option<i64> {
    let s = raw
        .trim()
        .trim_end_matches(['U', 'u', 'L', 'l'])
        .replace('_', "");
    if s.is_empty() {
        return None;
    }
    if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        i64::from_str_radix(hex, 16).ok()
    } else if let Some(neg) = s.strip_prefix('-') {
        let rest = neg.trim();
        parse_c_int_atom(rest).and_then(i64::checked_neg)
    } else {
        s.parse::<i64>().ok()
    }
}

fn eval_simple_define_expr(raw: &str, env: &BTreeMap<String, i64>) -> Option<i64> {
    let cleaned = raw
        .replace("(lmnk_status_t)", " ")
        .trim()
        .trim_start_matches('(')
        .trim_end_matches(')')
        .trim()
        .to_string();
    let inner = cleaned.trim_start_matches('(').trim_end_matches(')').trim();
    if inner.contains('|') {
        let mut acc = 0i64;
        for part in inner.split('|') {
            acc |= eval_simple_define_expr(part, env)?;
        }
        return Some(acc);
    }
    if inner.contains('*') {
        let mut acc = 1i64;
        for part in inner.split('*') {
            acc = acc.checked_mul(eval_simple_define_expr(part, env)?)?;
        }
        return Some(acc);
    }
    if let Some((lhs, rhs)) = inner.split_once("<<") {
        let l = eval_simple_define_expr(lhs, env)?;
        let r = eval_simple_define_expr(rhs, env)?;
        let shift = u32::try_from(r).ok()?;
        return l.checked_shl(shift);
    }
    parse_c_int_atom(inner).or_else(|| env.get(inner).copied())
}

fn parse_scalar_typedefs(types_h: &str) -> BTreeMap<String, String> {
    let clean = strip_comments_preserve_lines(types_h);
    let mut map = BTreeMap::new();
    for raw_line in clean.lines() {
        let line = collapse_ws(raw_line);
        let Some(after) = line.strip_prefix("typedef ") else {
            continue;
        };
        if after.starts_with("struct") || !after.ends_with(';') {
            continue;
        }
        let body = after.trim_end_matches(';').trim();
        if let Ok((base, alias)) = split_c_decl_type_and_name(body)
            && alias.starts_with("lmnk_")
        {
            map.insert(alias, base);
        }
    }
    map
}

fn constant_group_for_name(name: &str) -> Option<&'static str> {
    if matches!(
        name,
        "LMNK_ABI_VERSION_MAJOR"
            | "LMNK_ABI_VERSION_MINOR"
            | "LMNK_ABI_VERSION_PATCH"
            | "LMNK_ABI_VERSION_HEX"
            | "LMNK_ABI_COMPAT_MASK"
            | "LMNK_OK"
    ) || name.starts_with("LMNK_ERR_")
        || name.starts_with("LMNK_CAP_")
    {
        return None;
    }
    if name.starts_with("LMNK_SHADOW_") {
        return Some("shadow");
    }
    if name.starts_with("LMNK_LACUNA_")
        || name.starts_with("LMNK_LANES4_")
        || name.starts_with("LMNK_REJECT_")
    {
        return Some("lacuna_reject");
    }
    if name.starts_with("LMNK_POLICY_TAG_") || name.starts_with("LMNK_RESTRICT_") {
        return Some("policy_tags_restrict");
    }
    if name.starts_with("LMNK_CLEARANCE_")
        || name.starts_with("LMNK_PULSE_")
        || name.starts_with("LMNK_PORT_OBS_")
        || name.starts_with("LMNK_TEMPORAL_KIND_")
        || name.starts_with("LMNK_TENSION_KIND_")
    {
        return Some("clearance_pulse");
    }
    if name.starts_with("LMNK_CONTAINER_") || name.starts_with("LMNK_SECTION_") {
        return Some("container");
    }
    if name.starts_with("LMNK_TOPOLOGY_")
        || name.starts_with("LMNK_PORT_ROLE_")
        || name.starts_with("LMNK_LANE_")
        || name.starts_with("LMNK_DECISION_")
        || name.starts_with("LMNK_KERNEL_MODE_")
        || name.starts_with("LMNK_BOUND_")
        || name.starts_with("LMNK_TRACE_")
    {
        return Some("topology_kernel_banks");
    }
    Some("capacities_scales")
}

fn param_direction(name: &str, c_type: &str) -> &'static str {
    if !c_type.contains('*') || c_type.starts_with("const ") {
        "in"
    } else if name.ends_with("_inout") {
        "inout"
    } else {
        "out"
    }
}

fn param_is_nullable(fn_name: &str, param_name: &str) -> bool {
    matches!(
        (fn_name, param_name),
        ("lmnk_kernel_step", "decision_out")
            | ("lmnk_container_write", "sections")
            | ("lmnk_container_write", "buf_out")
    )
}

fn parse_header_defines(types_h: &str) -> Result<ParsedDefines, String> {
    let mut joined: Vec<String> = Vec::new();
    let mut cur = String::new();
    for raw_line in types_h.lines() {
        let line = raw_line.trim_end_matches('\r');
        if let Some(prefix) = line.strip_suffix('\\') {
            cur.push_str(prefix);
            cur.push(' ');
        } else {
            cur.push_str(line);
            joined.push(std::mem::take(&mut cur));
        }
    }
    if !cur.is_empty() {
        joined.push(cur);
    }

    let mut abi_version_string: Option<String> = None;
    let mut nums = BTreeMap::new();
    let mut caps = Vec::new();
    let mut statuses = Vec::new();

    for line in joined {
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
        let Some(body_raw) = parts.next() else {
            continue;
        };
        let body = body_raw.trim();
        if name == "LMNK_ABI_VERSION_STRING" {
            if let Some(inner) = body.strip_prefix('"').and_then(|s| s.strip_suffix('"')) {
                abi_version_string = Some(inner.to_string());
            }
            continue;
        }
        if body.is_empty() || body.starts_with('"') {
            continue;
        }
        if name.starts_with("LMNK_CAP_") {
            let inner = body.trim_start_matches('(').trim_end_matches(')').trim();
            let Some((_, bit_str)) = inner.split_once("<<") else {
                return Err(format!(
                    "ABI manifest: capability macro `{name}` missing `<<` bit shift"
                ));
            };
            let bit_i64 = parse_c_int_atom(bit_str).ok_or_else(|| {
                format!("ABI manifest: invalid shift bit in `{name}`: `{bit_str}`")
            })?;
            let bit = u32::try_from(bit_i64)
                .map_err(|_| format!("ABI manifest: negative bit index in `{name}`"))?;
            let mask = 1u64
                .checked_shl(bit)
                .ok_or_else(|| format!("ABI manifest: bit overflow in `{name}`"))?;
            caps.push(CapFlagEntry {
                name: name.to_string(),
                bit,
                mask,
            });
            continue;
        }
        if name == "LMNK_OK" || name.starts_with("LMNK_ERR_") {
            let val_i64 = eval_simple_define_expr(body, &nums).ok_or_else(|| {
                format!("ABI manifest: failed to evaluate status `{name}` = `{body}`")
            })?;
            let code = i32::try_from(val_i64)
                .map_err(|_| format!("ABI manifest: status `{name}` out of i32 range"))?;
            let band = status_band_for_code(code)?;
            statuses.push(StatusEntry {
                name: name.to_string(),
                code,
                band,
            });
            nums.insert(name.to_string(), val_i64);
            continue;
        }
        if let Some(val) = eval_simple_define_expr(body, &nums) {
            nums.insert(name.to_string(), val);
        }
    }

    let abi_version_string = abi_version_string.ok_or_else(|| {
        format!("ABI manifest: missing `LMNK_ABI_VERSION_STRING` in `{C_TYPES_HEADER_REL_PATH}`")
    })?;

    Ok(ParsedDefines {
        abi_version_string,
        nums,
        caps,
        statuses,
    })
}

fn split_c_decl_type_and_name(decl: &str) -> Result<(String, String), String> {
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
        return Err(format!("ABI manifest: malformed C declaration `{decl}`"));
    }
    let name = trimmed[start..end].to_string();
    let c_type = normalize_c_type(&trimmed[..start]);
    if c_type.is_empty() {
        return Err(format!("ABI manifest: empty C type in `{decl}`"));
    }
    Ok((c_type, name))
}

fn parse_c_structs_with_fields(
    types_h: &str,
    nums: &BTreeMap<String, i64>,
) -> Result<(Vec<CStructDecl>, BTreeSet<String>), String> {
    let clean = strip_comments_preserve_lines(types_h);
    let mut structs = Vec::new();
    let mut rest = clean.as_str();
    while let Some(pos) = rest.find("typedef struct") {
        let after = &rest[pos + "typedef struct".len()..];
        let Some(brace_open) = after.find('{') else {
            return Err("ABI manifest: `typedef struct` missing `{`".to_string());
        };
        let body_start = &after[brace_open + 1..];
        let Some(brace_close) = body_start.find('}') else {
            return Err("ABI manifest: `typedef struct` missing `}`".to_string());
        };
        let body = &body_start[..brace_close];
        let after_close = &body_start[brace_close + 1..];
        let Some(semi) = after_close.find(';') else {
            return Err("ABI manifest: `typedef struct` missing `;`".to_string());
        };
        let alias = collapse_ws(&after_close[..semi]);
        if alias.is_empty() {
            return Err("ABI manifest: empty typedef struct alias".to_string());
        }

        let mut fields = Vec::new();
        for stmt in body.split(';') {
            let s = collapse_ws(stmt);
            if s.is_empty() {
                continue;
            }
            let (base_decl, array_len) = if let Some(lbrack) = s.find('[') {
                let rbrack = s
                    .find(']')
                    .ok_or_else(|| format!("ABI manifest: missing `]` in `{alias}` field `{s}`"))?;
                let dim_raw = s[lbrack + 1..rbrack].trim();
                let dim_val = if let Some(n) = parse_c_int_atom(dim_raw) {
                    n
                } else if let Some(&n) = nums.get(dim_raw) {
                    n
                } else {
                    return Err(format!(
                        "ABI manifest: unresolved array dimension `{dim_raw}` in `{alias}`"
                    ));
                };
                let dim = u32::try_from(dim_val).map_err(|_| {
                    format!("ABI manifest: invalid array dimension `{dim_val}` in `{alias}`")
                })?;
                (&s[..lbrack], Some(dim))
            } else {
                (s.as_str(), None)
            };
            let (c_type, name) = split_c_decl_type_and_name(base_decl)?;
            fields.push(CFieldDecl {
                name,
                c_type,
                array_len,
            });
        }
        structs.push(CStructDecl { alias, fields });
        rest = &after_close[semi + 1..];
    }

    let mut init_helpers = BTreeSet::new();
    let mut scan = clean.as_str();
    while let Some(pos) = scan.find("_init(void)") {
        let prefix = &scan[..pos];
        let start = prefix
            .rfind(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
            .map_or(0, |idx| idx + 1);
        let fn_name = format!("{}_init", &prefix[start..]);
        if fn_name.starts_with("lmnk_") {
            init_helpers.insert(fn_name);
        }
        scan = &scan[pos + "_init(void)".len()..];
    }

    Ok((structs, init_helpers))
}

fn eval_layout_expr(raw: &str, ptr_bytes: u32) -> Result<u32, String> {
    let mut norm = collapse_ws(raw);
    let ptr_str = ptr_bytes.to_string();
    norm = norm
        .replace("sizeof(const uint8_t*)", &ptr_str)
        .replace("sizeof(const uint8_t *)", &ptr_str)
        .replace("sizeof(size_t)", &ptr_str)
        .replace("LMNK_ALIGNOF(const uint8_t*)", &ptr_str)
        .replace("LMNK_ALIGNOF(const uint8_t *)", &ptr_str)
        .replace("alignof(const uint8_t*)", &ptr_str)
        .replace("alignof(const uint8_t *)", &ptr_str)
        .replace("LMNK_ALIGNOF(uint64_t)", "8")
        .replace("alignof(uint64_t)", "8");
    let mut total: u32 = 0;
    for term in norm.split('+') {
        let cleaned = term.trim().trim_end_matches(['U', 'u', 'L', 'l']);
        let val = cleaned.parse::<u32>().map_err(|_| {
            format!("ABI manifest: failed to evaluate layout expr `{raw}` (`{norm}`)")
        })?;
        total = total
            .checked_add(val)
            .ok_or_else(|| format!("ABI manifest: layout sum overflow in `{raw}`"))?;
    }
    Ok(total)
}

type LayoutPairMap = BTreeMap<String, (u32, u32)>;
type FieldOffsetMap = BTreeMap<(String, String), (u32, u32)>;

fn parse_static_size_align(types_h: &str) -> Result<(LayoutPairMap, LayoutPairMap), String> {
    let clean = collapse_ws(&strip_comments_preserve_lines(types_h));
    let mut sizes = BTreeMap::new();
    let mut aligns = BTreeMap::new();

    for stmt in clean.split(';') {
        let s = stmt.trim();
        let Some(pos) = s.find("LMNK_STATIC_ASSERT(") else {
            continue;
        };
        let after = &s[pos + "LMNK_STATIC_ASSERT(".len()..];
        let Some((cond_raw, _msg)) = after.split_once(',') else {
            continue;
        };
        let cond = cond_raw.trim();
        let Some((lhs, rhs)) = cond.split_once("==") else {
            continue;
        };
        let lhs = lhs.trim();
        let rhs = rhs.trim();
        if let Some(ty) = lhs
            .strip_prefix("sizeof(")
            .and_then(|x| x.strip_suffix(')'))
        {
            let v64 = eval_layout_expr(rhs, 8)?;
            let v32 = eval_layout_expr(rhs, 4)?;
            sizes.insert(ty.trim().to_string(), (v64, v32));
        } else if let Some(ty) = lhs
            .strip_prefix("LMNK_ALIGNOF(")
            .and_then(|x| x.strip_suffix(')'))
        {
            let v64 = eval_layout_expr(rhs, 8)?;
            let v32 = eval_layout_expr(rhs, 4)?;
            aligns.insert(ty.trim().to_string(), (v64, v32));
        }
    }

    Ok((sizes, aligns))
}

fn parse_smoke_offsets(smoke_cpp: &str) -> Result<FieldOffsetMap, String> {
    let clean = collapse_ws(&strip_comments_preserve_lines(smoke_cpp));
    let mut offsets = BTreeMap::new();

    for stmt in clean.split(';') {
        let s = stmt.trim();
        let Some(pos) = s.find("static_assert(") else {
            continue;
        };
        let Some(inner) = s[pos + "static_assert(".len()..].strip_suffix(')') else {
            continue;
        };
        let inner = inner.trim();
        let Some(after_off) = inner.strip_prefix("offsetof(") else {
            continue;
        };
        let Some((args_part, rhs_part)) = after_off.split_once("==") else {
            continue;
        };
        let args = args_part.trim().trim_end_matches(')').trim();
        let Some((ty, field)) = args.split_once(',') else {
            continue;
        };
        let rhs = rhs_part.trim();
        let v64 = eval_layout_expr(rhs, 8)?;
        let v32 = eval_layout_expr(rhs, 4)?;
        offsets.insert(
            (ty.trim().to_string(), field.trim().to_string()),
            (v64, v32),
        );
    }

    Ok(offsets)
}

fn parse_exported_functions(abi_h: &str) -> Result<Vec<CFnDecl>, String> {
    let clean = collapse_ws(&strip_comments_preserve_lines(abi_h));
    let mut fns = Vec::new();
    for stmt in clean.split(';') {
        let s = stmt.trim();
        let Some(api_pos) = s.find("LMNK_API") else {
            continue;
        };
        let after_api = &s[api_pos + "LMNK_API".len()..];
        let Some(call_pos) = after_api.find("LMNK_CALL") else {
            continue;
        };
        let return_type = normalize_c_type(&after_api[..call_pos]);
        let after_call = after_api[call_pos + "LMNK_CALL".len()..].trim();
        let Some(lparen) = after_call.find('(') else {
            return Err(format!("ABI manifest: function decl missing `(`: `{s}`"));
        };
        let Some(rparen) = after_call.rfind(')') else {
            return Err(format!("ABI manifest: function decl missing `)`: `{s}`"));
        };
        let name = collapse_ws(&after_call[..lparen]);
        let params_raw = after_call[lparen + 1..rparen].trim();
        let mut params = Vec::new();
        if params_raw != "void" && !params_raw.is_empty() {
            for p in params_raw.split(',') {
                let (c_type, pname) = split_c_decl_type_and_name(p)?;
                params.push(CFnParam {
                    name: pname,
                    c_type,
                });
            }
        }
        fns.push(CFnDecl {
            name,
            return_type,
            params,
        });
    }
    Ok(fns)
}

fn direction_label(dir: PodDirection) -> &'static str {
    match dir {
        PodDirection::Input => "input",
        PodDirection::Output => "output",
        PodDirection::Bidirectional => "bidirectional",
    }
}

/// Returns live `(exported_fn_count, total_pod_count, versioned_pod_count)` parsed strictly from
/// the C headers (`lmnk_types.h` and `lmnk_abi.h`) so companion maps never hardcode ABI counts.
pub fn inspect_live_abi_counts(repo_root: &Path) -> Result<(usize, usize, usize), String> {
    let types_h = fs::read_to_string(repo_root.join(C_TYPES_HEADER_REL_PATH))
        .map_err(|e| format!("ABI manifest: failed to read `{C_TYPES_HEADER_REL_PATH}`: {e}"))?;
    let abi_h = fs::read_to_string(repo_root.join(C_ABI_HEADER_REL_PATH))
        .map_err(|e| format!("ABI manifest: failed to read `{C_ABI_HEADER_REL_PATH}`: {e}"))?;
    let defines = parse_header_defines(&types_h)?;
    let (structs, _) = parse_c_structs_with_fields(&types_h, &defines.nums)?;
    let functions = parse_exported_functions(&abi_h)?;
    let versioned = structs
        .iter()
        .filter(|st| {
            st.fields
                .first()
                .is_some_and(|f| f.name == "struct_size" && f.c_type == "uint32_t")
        })
        .count();
    Ok((functions.len(), structs.len(), versioned))
}

/// Renders the deterministic, machine-readable `ffi/abi_manifest.json` static contract IR
/// derived strictly from `lmnk_types.h`, `lmnk_abi.h`, `test_c_abi_smoke.cpp`,
/// `substrate/interpretation/ffi/src/types.rs` (`PrefixPod::MIN_PREFIX_SIZE`), and
/// [`MONITORED_WIRE_PODS`].
pub fn render_abi_manifest_json(repo_root: &Path) -> Result<String, String> {
    let types_h = fs::read_to_string(repo_root.join(C_TYPES_HEADER_REL_PATH))
        .map_err(|e| format!("ABI manifest: failed to read `{C_TYPES_HEADER_REL_PATH}`: {e}"))?;
    let abi_h = fs::read_to_string(repo_root.join(C_ABI_HEADER_REL_PATH))
        .map_err(|e| format!("ABI manifest: failed to read `{C_ABI_HEADER_REL_PATH}`: {e}"))?;
    let smoke_cpp = fs::read_to_string(repo_root.join(C_ABI_SMOKE_TEST_REL_PATH))
        .map_err(|e| format!("ABI manifest: failed to read `{C_ABI_SMOKE_TEST_REL_PATH}`: {e}"))?;
    let ffi_types_rs = fs::read_to_string(repo_root.join(FFI_TYPES_RS_REL_PATH))
        .map_err(|e| format!("ABI manifest: failed to read `{FFI_TYPES_RS_REL_PATH}`: {e}"))?;

    render_abi_manifest_from_sources(&types_h, &abi_h, &smoke_cpp, &ffi_types_rs)
}

fn render_abi_manifest_from_sources(
    types_h: &str,
    abi_h: &str,
    smoke_cpp: &str,
    ffi_types_rs: &str,
) -> Result<String, String> {
    let defines = parse_header_defines(types_h)?;
    let typedefs = parse_scalar_typedefs(types_h);
    let (structs, init_helpers) = parse_c_structs_with_fields(types_h, &defines.nums)?;
    let (sizes, aligns) = parse_static_size_align(types_h)?;
    let offsets = parse_smoke_offsets(smoke_cpp)?;
    let functions = parse_exported_functions(abi_h)?;
    let ffi_parsed = ParsedRustFile::from_source(ffi_types_rs.to_string());
    let rust_min_prefixes = extract_prefix_pod_min_sizes(&ffi_parsed.source, &ffi_parsed.ir)
        .map_err(|e| format!("ABI manifest (`{FFI_TYPES_RS_REL_PATH}`): {e}"))?;

    let major = *defines
        .nums
        .get("LMNK_ABI_VERSION_MAJOR")
        .ok_or("ABI manifest: missing LMNK_ABI_VERSION_MAJOR")?;
    let minor = *defines
        .nums
        .get("LMNK_ABI_VERSION_MINOR")
        .ok_or("ABI manifest: missing LMNK_ABI_VERSION_MINOR")?;
    let patch = *defines
        .nums
        .get("LMNK_ABI_VERSION_PATCH")
        .ok_or("ABI manifest: missing LMNK_ABI_VERSION_PATCH")?;
    let ver_hex = *defines
        .nums
        .get("LMNK_ABI_VERSION_HEX")
        .ok_or("ABI manifest: missing LMNK_ABI_VERSION_HEX")?;
    let compat_mask = *defines
        .nums
        .get("LMNK_ABI_COMPAT_MASK")
        .ok_or("ABI manifest: missing LMNK_ABI_COMPAT_MASK")?;
    let container_ver = *defines
        .nums
        .get("LMNK_CONTAINER_FORMAT_VERSION")
        .ok_or("ABI manifest: missing LMNK_CONTAINER_FORMAT_VERSION")?;

    let mut wire_meta: BTreeMap<&str, (&str, PodDirection)> = BTreeMap::new();
    for pod in MONITORED_WIRE_PODS {
        if let Some(c_td) = pod.c_typedef {
            wire_meta.insert(c_td, (pod.rust_name, pod.direction));
        }
    }

    let mut out = String::with_capacity(24 * 1024);
    out.push_str("{\n");
    out.push_str("  \"schema_version\": 1,\n");
    out.push_str("  \"generated_by\": \"cargo xtask --abi-manifest\",\n");
    let _ = writeln!(
        out,
        "  \"sources\": [{}, {}, {}],",
        json_escape(C_TYPES_HEADER_REL_PATH),
        json_escape(C_ABI_HEADER_REL_PATH),
        json_escape(C_ABI_SMOKE_TEST_REL_PATH),
    );
    out.push_str("  \"abi\": {\n");
    let _ = writeln!(out, "    \"version_major\": {major},");
    let _ = writeln!(out, "    \"version_minor\": {minor},");
    let _ = writeln!(out, "    \"version_patch\": {patch},");
    let _ = writeln!(
        out,
        "    \"version_string\": {},",
        json_escape(&defines.abi_version_string)
    );
    let _ = writeln!(out, "    \"version_hex\": \"0x{ver_hex:08X}\",");
    let _ = writeln!(out, "    \"compat_mask\": \"0x{compat_mask:08X}\",");
    let _ = writeln!(
        out,
        "    \"container_format_version\": \"0x{container_ver:08X}\","
    );
    out.push_str("    \"byte_order\": \"little_endian\",\n");
    out.push_str("    \"calling_convention\": \"cdecl\",\n");
    out.push_str("    \"library_stem\": \"liminika_ffi\",\n");
    out.push_str("    \"max_prefix_tail_slack\": 256,\n");
    out.push_str("    \"error_atomicity_exceptions\": 0\n");
    out.push_str("  },\n");

    // Scalar typedefs
    out.push_str("  \"typedefs\": {\n");
    for (idx, (alias, base)) in typedefs.iter().enumerate() {
        let comma = if idx + 1 < typedefs.len() { "," } else { "" };
        let _ = writeln!(
            out,
            "    {}: {}{comma}",
            json_escape(alias),
            json_escape(base),
        );
    }
    out.push_str("  },\n");

    // 4 semantic status bands + ok
    out.push_str("  \"status_bands\": [\n");
    out.push_str("    {\"band\": \"ok\", \"min\": 0, \"max\": 0},\n");
    out.push_str("    {\"band\": \"call_boundary\", \"min\": -9, \"max\": -1},\n");
    out.push_str("    {\"band\": \"domain_state\", \"min\": -19, \"max\": -10},\n");
    out.push_str("    {\"band\": \"wire_container\", \"min\": -29, \"max\": -20},\n");
    out.push_str("    {\"band\": \"confinement_security\", \"min\": -39, \"max\": -30}\n");
    out.push_str("  ],\n");

    // Status codes
    out.push_str("  \"status_codes\": [\n");
    for (idx, st) in defines.statuses.iter().enumerate() {
        let comma = if idx + 1 < defines.statuses.len() {
            ","
        } else {
            ""
        };
        let _ = writeln!(
            out,
            "    {{\"name\": {}, \"code\": {}, \"band\": {}}}{comma}",
            json_escape(&st.name),
            st.code,
            json_escape(st.band),
        );
    }
    out.push_str("  ],\n");

    // Capability flags
    out.push_str("  \"capability_flags\": [\n");
    for (idx, cap) in defines.caps.iter().enumerate() {
        let comma = if idx + 1 < defines.caps.len() {
            ","
        } else {
            ""
        };
        let _ = writeln!(
            out,
            "    {{\"name\": {}, \"bit\": {}, \"mask\": {}}}{comma}",
            json_escape(&cap.name),
            cap.bit,
            cap.mask,
        );
    }
    out.push_str("  ],\n");

    // Grouped numeric wire constants derived from `lmnk_types.h`
    let mut grouped_consts: BTreeMap<&'static str, Vec<(&String, i64)>> = BTreeMap::new();
    for (name, &val) in &defines.nums {
        if let Some(group) = constant_group_for_name(name) {
            grouped_consts.entry(group).or_default().push((name, val));
        }
    }
    out.push_str("  \"constants\": {\n");
    for (g_idx, (group, items)) in grouped_consts.iter().enumerate() {
        let g_comma = if g_idx + 1 < grouped_consts.len() {
            ","
        } else {
            ""
        };
        let _ = writeln!(out, "    {}: {{", json_escape(group));
        for (i_idx, (cname, cval)) in items.iter().enumerate() {
            let i_comma = if i_idx + 1 < items.len() { "," } else { "" };
            let _ = writeln!(out, "      {}: {cval}{i_comma}", json_escape(cname));
        }
        let _ = writeln!(out, "    }}{g_comma}");
    }
    out.push_str("  },\n");

    // Exported functions
    out.push_str("  \"functions\": [\n");
    for (f_idx, func) in functions.iter().enumerate() {
        let f_comma = if f_idx + 1 < functions.len() { "," } else { "" };
        out.push_str("    {\n");
        let _ = writeln!(out, "      \"name\": {},", json_escape(&func.name));
        let _ = writeln!(
            out,
            "      \"return_type\": {},",
            json_escape(&func.return_type)
        );
        if func.return_type == "const char*" {
            out.push_str("      \"returns_static_cstr\": true,\n");
        }
        if func.params.is_empty() {
            out.push_str("      \"params\": []\n");
        } else {
            out.push_str("      \"params\": [\n");
            for (p_idx, p) in func.params.iter().enumerate() {
                let p_comma = if p_idx + 1 < func.params.len() {
                    ","
                } else {
                    ""
                };
                let dir = param_direction(&p.name, &p.c_type);
                if p.c_type.contains('*') {
                    let nullable = param_is_nullable(&func.name, &p.name);
                    let _ = writeln!(
                        out,
                        "        {{\"name\": {}, \"c_type\": {}, \"direction\": {}, \
                         \"nullable\": {nullable}}}{p_comma}",
                        json_escape(&p.name),
                        json_escape(&p.c_type),
                        json_escape(dir),
                    );
                } else {
                    let _ = writeln!(
                        out,
                        "        {{\"name\": {}, \"c_type\": {}, \"direction\": {}}}{p_comma}",
                        json_escape(&p.name),
                        json_escape(&p.c_type),
                        json_escape(dir),
                    );
                }
            }
            out.push_str("      ]\n");
        }
        let _ = writeln!(out, "    }}{f_comma}");
    }
    out.push_str("  ],\n");

    // All 36 POD structs
    out.push_str("  \"pods\": [\n");
    for (s_idx, st) in structs.iter().enumerate() {
        let s_comma = if s_idx + 1 < structs.len() { "," } else { "" };
        let &(size_64, size_32) = sizes.get(&st.alias).ok_or_else(|| {
            format!(
                "ABI manifest: missing `LMNK_STATIC_ASSERT(sizeof({}))` in `{C_TYPES_HEADER_REL_PATH}`",
                st.alias
            )
        })?;
        let &(align_64, align_32) = aligns.get(&st.alias).ok_or_else(|| {
            format!(
                "ABI manifest: missing `LMNK_STATIC_ASSERT(LMNK_ALIGNOF({}))` in `{C_TYPES_HEADER_REL_PATH}`",
                st.alias
            )
        })?;
        let pointer_free = !st.fields.iter().any(|f| f.c_type.contains('*'));
        let struct_size_versioned = st
            .fields
            .first()
            .is_some_and(|f| f.name == "struct_size" && f.c_type == "uint32_t");
        let expected_init = st
            .alias
            .strip_suffix("_t")
            .map(|stem| format!("{stem}_init"));
        let init_helper = expected_init
            .as_deref()
            .filter(|name| init_helpers.contains(*name));
        if struct_size_versioned {
            if !size_64.is_multiple_of(8) || size_64 != size_32 || align_64 != 8 || align_32 != 8 {
                return Err(format!(
                    "ABI manifest: versioned POD `{}` must satisfy size%8==0 and align==8 \
                     (got size=({size_64},{size_32}), align=({align_64},{align_32}))",
                    st.alias
                ));
            }
            if init_helper.is_none() {
                return Err(format!(
                    "ABI manifest: versioned POD `{}` is missing its `lmnk_*_init(void)` helper",
                    st.alias
                ));
            }
        }

        out.push_str("    {\n");
        let _ = writeln!(out, "      \"c_type\": {},", json_escape(&st.alias));
        if let Some((rust_name, dir)) = wire_meta.get(st.alias.as_str()) {
            let _ = writeln!(out, "      \"rust_type\": {},", json_escape(rust_name));
            let _ = writeln!(
                out,
                "      \"direction\": {},",
                json_escape(direction_label(*dir))
            );
        }
        let _ = writeln!(out, "      \"pointer_free\": {pointer_free},");
        let _ = writeln!(
            out,
            "      \"struct_size_versioned\": {struct_size_versioned},"
        );
        if struct_size_versioned {
            let Some((rust_name, _)) = wire_meta.get(st.alias.as_str()) else {
                return Err(format!(
                    "ABI manifest: versioned POD `{}` missing from MONITORED_WIRE_PODS",
                    st.alias
                ));
            };
            let min_expr = rust_min_prefixes.get(*rust_name).ok_or_else(|| {
                format!(
                    "ABI manifest: missing `impl PrefixPod for {rust_name}` in \
                     `{FFI_TYPES_RS_REL_PATH}`"
                )
            })?;
            let min_prefix = match *min_expr {
                PrefixMinSizeExpr::SizeOfSelf => size_64,
                PrefixMinSizeExpr::Explicit(v) => {
                    if v == 0 || v > size_64 || !v.is_multiple_of(8) {
                        return Err(format!(
                            "ABI manifest: `{rust_name}::MIN_PREFIX_SIZE` ({v}) is invalid for \
                             sizeof({}) == {size_64}",
                            st.alias
                        ));
                    }
                    v
                }
            };
            let _ = writeln!(out, "      \"min_prefix_size\": {min_prefix},");
        }
        if let Some(helper) = init_helper {
            let _ = writeln!(
                out,
                "      \"c_inline_init_helper\": {},",
                json_escape(helper)
            );
        }
        if size_64 == size_32 && align_64 == align_32 {
            let _ = writeln!(out, "      \"size\": {size_64},");
            let _ = writeln!(out, "      \"align\": {align_64},");
        } else {
            let _ = writeln!(out, "      \"size_64\": {size_64},");
            let _ = writeln!(out, "      \"size_32\": {size_32},");
            let _ = writeln!(out, "      \"align_64\": {align_64},");
            let _ = writeln!(out, "      \"align_32\": {align_32},");
        }
        out.push_str("      \"fields\": [\n");
        for (fl_idx, field) in st.fields.iter().enumerate() {
            let fl_comma = if fl_idx + 1 < st.fields.len() {
                ","
            } else {
                ""
            };
            let &(off_64, off_32) = offsets
                .get(&(st.alias.clone(), field.name.clone()))
                .ok_or_else(|| {
                    format!(
                        "ABI manifest: missing `offsetof({}, {})` assertion in `{C_ABI_SMOKE_TEST_REL_PATH}`",
                        st.alias, field.name
                    )
                })?;
            let mut fobj = format!(
                "        {{\"name\": {}, \"c_type\": {}",
                json_escape(&field.name),
                json_escape(&field.c_type),
            );
            if let Some(len) = field.array_len {
                let _ = write!(fobj, ", \"array_len\": {len}");
            }
            if off_64 == off_32 {
                let _ = write!(fobj, ", \"offset\": {off_64}");
            } else {
                let _ = write!(fobj, ", \"offset_64\": {off_64}, \"offset_32\": {off_32}");
            }
            fobj.push('}');
            let _ = writeln!(out, "{fobj}{fl_comma}");
        }
        out.push_str("      ]\n");
        let _ = writeln!(out, "    }}{s_comma}");
    }
    out.push_str("  ]\n");
    out.push_str("}\n");

    validate_rendered_manifest_json(&out)?;
    Ok(out)
}

fn validate_rendered_manifest_json(json_text: &str) -> Result<(), String> {
    let parsed = parse_json(json_text)
        .map_err(|e| format!("ABI manifest: generated JSON failed RFC 8259 parse: {e}"))?;
    if parsed.get("schema_version").and_then(JsonValue::as_u64) != Some(1) {
        return Err("ABI manifest: schema_version must equal 1".to_string());
    }
    let funcs = parsed
        .get("functions")
        .and_then(JsonValue::as_array)
        .ok_or("ABI manifest: missing `functions` array")?;
    if funcs.len() != 18 {
        return Err(format!(
            "ABI manifest: expected 18 exported functions, found {}",
            funcs.len()
        ));
    }
    let pods = parsed
        .get("pods")
        .and_then(JsonValue::as_array)
        .ok_or("ABI manifest: missing `pods` array")?;
    if pods.len() != 36 {
        return Err(format!(
            "ABI manifest: expected 36 POD structs, found {}",
            pods.len()
        ));
    }
    let versioned = pods
        .iter()
        .filter(|p| p.get("struct_size_versioned").and_then(JsonValue::as_bool) == Some(true))
        .count();
    if versioned != 13 {
        return Err(format!(
            "ABI manifest: expected 13 struct_size-versioned PODs, found {versioned}"
        ));
    }
    let statuses = parsed
        .get("status_codes")
        .and_then(JsonValue::as_array)
        .ok_or("ABI manifest: missing `status_codes` array")?;
    if statuses.len() != 16 {
        return Err(format!(
            "ABI manifest: expected 16 status codes, found {}",
            statuses.len()
        ));
    }
    let abi_obj = parsed
        .get("abi")
        .ok_or("ABI manifest: missing `abi` object")?;
    if abi_obj
        .get("calling_convention")
        .and_then(JsonValue::as_str)
        != Some("cdecl")
    {
        return Err("ABI manifest: abi.calling_convention must equal \"cdecl\"".to_string());
    }
    if abi_obj.get("library_stem").and_then(JsonValue::as_str) != Some("liminika_ffi") {
        return Err("ABI manifest: abi.library_stem must equal \"liminika_ffi\"".to_string());
    }
    if parsed
        .get("typedefs")
        .and_then(JsonValue::as_object)
        .is_none()
    {
        return Err("ABI manifest: missing `typedefs` object".to_string());
    }
    if parsed
        .get("constants")
        .and_then(JsonValue::as_object)
        .is_none()
    {
        return Err("ABI manifest: missing `constants` object".to_string());
    }
    let caps = parsed
        .get("capability_flags")
        .and_then(JsonValue::as_array)
        .ok_or("ABI manifest: missing `capability_flags` array")?;
    if caps.len() != 9 {
        return Err(format!(
            "ABI manifest: expected 9 capability flags, found {}",
            caps.len()
        ));
    }
    Ok(())
}

/// Verifies that `ffi/abi_manifest.json` exists, is valid LF-only RFC 8259 JSON, and matches the
/// live C headers and C++20 layout assertions verbatim.
pub fn check_abi_manifest_freshness(repo_root: &Path) -> Vec<String> {
    let expected = match render_abi_manifest_json(repo_root) {
        Ok(s) => s,
        Err(e) => return vec![e],
    };
    let manifest_path = repo_root.join(ABI_MANIFEST_REL_PATH);
    if !manifest_path.is_file() {
        return vec![format!(
            "ABI manifest gate: missing `{ABI_MANIFEST_REL_PATH}`; generate with \
             `cargo xtask --sync-maps`"
        )];
    }
    let Ok(actual) = fs::read_to_string(&manifest_path) else {
        return vec![format!(
            "ABI manifest gate: failed to read `{ABI_MANIFEST_REL_PATH}`"
        )];
    };
    check_manifest_content_freshness(&actual, &expected)
}

fn check_manifest_content_freshness(actual: &str, expected: &str) -> Vec<String> {
    if actual.contains('\r') {
        return vec![format!(
            "ABI manifest gate: `{ABI_MANIFEST_REL_PATH}` contains CR (`\\r`); regenerate with \
             `cargo xtask --sync-maps`"
        )];
    }
    if let Err(e) = parse_json(actual) {
        return vec![format!(
            "ABI manifest gate: `{ABI_MANIFEST_REL_PATH}` is malformed JSON: {e}"
        )];
    }
    if actual != expected {
        return vec![format!(
            "ABI manifest gate: `{ABI_MANIFEST_REL_PATH}` is stale; regenerate with \
             `cargo xtask --sync-maps`"
        )];
    }
    Vec::new()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn abi_manifest_single_ssot_derives_all_18_exports_and_36_pods() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .expect("workspace root");
        let rendered = render_abi_manifest_json(root).expect("render abi_manifest.json");
        let parsed = parse_json(&rendered).expect("valid RFC 8259 JSON");
        let funcs = parsed
            .get("functions")
            .and_then(JsonValue::as_array)
            .expect("functions array");
        assert_eq!(funcs.len(), 18);
        assert!(
            funcs.iter().any(
                |f| f.get("name").and_then(JsonValue::as_str) == Some("lmnk_topology_finalize")
            )
        );

        let pods = parsed
            .get("pods")
            .and_then(JsonValue::as_array)
            .expect("pods array");
        assert_eq!(pods.len(), 36);
        let section_view = pods
            .iter()
            .find(|p| {
                p.get("c_type").and_then(JsonValue::as_str) == Some("lmnk_container_section_view_t")
            })
            .expect("section_view pod");
        assert_eq!(
            section_view
                .get("pointer_free")
                .and_then(JsonValue::as_bool),
            Some(true)
        );
        assert_eq!(
            section_view.get("size").and_then(JsonValue::as_u64),
            Some(24)
        );
        assert_eq!(
            section_view.get("align").and_then(JsonValue::as_u64),
            Some(8)
        );

        let section_input = pods
            .iter()
            .find(|p| p.get("c_type").and_then(JsonValue::as_str) == Some("lmnk_section_input_t"))
            .expect("section_input pod");
        assert_eq!(
            section_input
                .get("pointer_free")
                .and_then(JsonValue::as_bool),
            Some(false)
        );
        assert_eq!(
            section_input.get("size_64").and_then(JsonValue::as_u64),
            Some(24)
        );
        assert_eq!(
            section_input.get("size_32").and_then(JsonValue::as_u64),
            Some(16)
        );
    }

    #[test]
    fn abi_manifest_freshness_catches_stale_and_malformed_json() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .expect("workspace root");
        let rendered = render_abi_manifest_json(root).expect("render abi_manifest.json");
        assert!(check_manifest_content_freshness(&rendered, &rendered).is_empty());

        let stale = rendered.replace("\"lmnk_topology_finalize\"", "\"lmnk_topology_stale\"");
        let stale_hits = check_manifest_content_freshness(&stale, &rendered);
        assert!(stale_hits.iter().any(|h| h.contains("stale")));

        let malformed_hits = check_manifest_content_freshness("{bad json", &rendered);
        assert!(malformed_hits.iter().any(|h| h.contains("malformed JSON")));

        let crlf = rendered.replace('\n', "\r\n");
        let cr_hits = check_manifest_content_freshness(&crlf, &rendered);
        assert!(cr_hits.iter().any(|h| h.contains("CR")));

        // Mutation control: drifting `MIN_PREFIX_SIZE` in `ffi/src/types.rs` must immediately
        // change the rendered manifest (making the previous JSON fail staleness) and invalid
        // overrides must fail closed.
        let types_h = fs::read_to_string(root.join(C_TYPES_HEADER_REL_PATH)).unwrap();
        let abi_h = fs::read_to_string(root.join(C_ABI_HEADER_REL_PATH)).unwrap();
        let smoke_cpp = fs::read_to_string(root.join(C_ABI_SMOKE_TEST_REL_PATH)).unwrap();
        let ffi_types_rs = fs::read_to_string(root.join(FFI_TYPES_RS_REL_PATH)).unwrap();

        let drifted_rs = ffi_types_rs.replacen(
            "impl PrefixPod for LmnkShadowSelectParams {",
            "impl PrefixPod for LmnkShadowSelectParams {\n    const MIN_PREFIX_SIZE: usize = 64;",
            1,
        );
        assert_ne!(drifted_rs, ffi_types_rs);
        let drifted_json =
            render_abi_manifest_from_sources(&types_h, &abi_h, &smoke_cpp, &drifted_rs)
                .expect("drifted valid override renders");
        let drift_hits = check_manifest_content_freshness(&rendered, &drifted_json);
        assert!(
            drift_hits.iter().any(|h| h.contains("stale")),
            "MIN_PREFIX_SIZE drift must trigger staleness"
        );

        let oversized_rs = ffi_types_rs.replacen(
            "impl PrefixPod for LmnkShadowSelectParams {",
            "impl PrefixPod for LmnkShadowSelectParams {\n    const MIN_PREFIX_SIZE: usize = 96;",
            1,
        );
        assert!(
            render_abi_manifest_from_sources(&types_h, &abi_h, &smoke_cpp, &oversized_rs)
                .unwrap_err()
                .contains("MIN_PREFIX_SIZE")
        );
    }
}
