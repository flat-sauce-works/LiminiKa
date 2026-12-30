// name: xtask/src/scanner/workflow_yaml.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Zero-dependency structural GitHub Actions workflow YAML and boolean `if:` expression parser
//! (`gh_expr_guarantees`, `parse_workflow_yaml`, inline comment/scalar/mapping utilities).

/// Returns `true` when `val_part` begins a YAML block scalar header (`|`, `>`, `|-`, `>-`, etc.).
pub fn is_yaml_block_scalar_header(val_part: &str) -> bool {
    let before_comment = match val_part.find(" #").or_else(|| val_part.find("\t#")) {
        Some(idx) => val_part[..idx].trim_end(),
        None => val_part.trim_end(),
    };
    let Some(rest) = before_comment
        .strip_prefix('|')
        .or_else(|| before_comment.strip_prefix('>'))
    else {
        return false;
    };
    let (mut saw_chomp, mut saw_indent) = (false, false);
    for b in rest.bytes() {
        if (b == b'-' || b == b'+') && !saw_chomp {
            saw_chomp = true;
        } else if (b'1'..=b'9').contains(&b) && !saw_indent {
            saw_indent = true;
        } else {
            return false;
        }
    }
    true
}

/// Strips an unquoted YAML `#` inline comment from `s`, preserving quoted `#` characters and
/// ignoring mid-word apostrophes (e.g. `Don't # comment`).
pub fn strip_yaml_inline_comment(s: &str) -> &str {
    let bytes = s.as_bytes();
    let (mut in_single, mut in_double, mut i) = (false, false, 0usize);
    while i < bytes.len() {
        let b = bytes[i];
        if in_double {
            if b == b'\\' {
                i += 2;
                continue;
            }
            if b == b'"' {
                in_double = false;
            }
        } else if in_single {
            if b == b'\'' {
                if i + 1 < bytes.len() && bytes[i + 1] == b'\'' {
                    i += 2;
                    continue;
                }
                in_single = false;
            }
        } else {
            let can_open_quote = i == 0
                || matches!(
                    bytes[i - 1],
                    b' ' | b'\t' | b':' | b',' | b'[' | b'{' | b'('
                );
            match b {
                b'"' if can_open_quote => in_double = true,
                b'\'' if can_open_quote => in_single = true,
                b'#' if i == 0 || bytes[i - 1] == b' ' || bytes[i - 1] == b'\t' => {
                    return s[..i].trim_end();
                }
                _ => {}
            }
        }
        i += 1;
    }
    s.trim_end()
}

/// Splits a YAML mapping entry `key: value` into `(key, trimmed_value)`.
pub fn split_yaml_mapping_entry(content: &str) -> Option<(&str, &str)> {
    let bytes = content.as_bytes();
    if bytes.is_empty() || matches!(bytes[0], b'\'' | b'"' | b'[' | b'{') {
        return None;
    }
    for (idx, &b) in bytes.iter().enumerate() {
        if b == b':' && (idx + 1 == bytes.len() || matches!(bytes[idx + 1], b' ' | b'\t')) {
            return Some((&content[..idx], content[idx + 1..].trim_start()));
        }
    }
    None
}

fn unquote_yaml_scalar(s: &str) -> String {
    let t = strip_yaml_inline_comment(s).trim();
    let b = t.as_bytes();
    if b.len() >= 2 && b[0] == b'\'' && b[b.len() - 1] == b'\'' {
        return t[1..b.len() - 1].replace("''", "'");
    }
    if b.len() >= 2 && b[0] == b'"' && b[b.len() - 1] == b'"' {
        let inner = &t[1..b.len() - 1];
        let mut out = String::with_capacity(inner.len());
        let mut chars = inner.chars();
        while let Some(ch) = chars.next() {
            if ch == '\\' {
                match chars.next() {
                    Some('"') => out.push('"'),
                    Some('\\') => out.push('\\'),
                    Some('n') => out.push('\n'),
                    Some('t') => out.push('\t'),
                    Some(other) => {
                        out.push('\\');
                        out.push(other);
                    }
                    None => out.push('\\'),
                }
            } else {
                out.push(ch);
            }
        }
        return out;
    }
    t.to_string()
}

fn contains_unquoted_gh_expr_delim(s: &str) -> bool {
    let bytes = s.as_bytes();
    let (mut in_single, mut in_double, mut i) = (false, false, 0usize);
    while i < bytes.len() {
        let b = bytes[i];
        if in_single {
            if b == b'\'' {
                if i + 1 < bytes.len() && bytes[i + 1] == b'\'' {
                    i += 2;
                    continue;
                }
                in_single = false;
            }
        } else if in_double {
            if b == b'\\' {
                i += 2;
                continue;
            }
            if b == b'"' {
                in_double = false;
            }
        } else if b == b'\'' {
            in_single = true;
        } else if b == b'"' {
            in_double = true;
        } else if (i + 2 < bytes.len() && &bytes[i..i + 3] == b"${{")
            || (i + 1 < bytes.len() && &bytes[i..i + 2] == b"}}")
        {
            return true;
        }
        i += 1;
    }
    false
}

fn step_expr_delims(b: u8, depth: &mut usize, quote: &mut u8) -> bool {
    if *quote != 0 {
        if b == *quote {
            *quote = 0;
        }
        return true;
    }
    match b {
        b'\'' | b'"' => *quote = b,
        b'(' => *depth += 1,
        b')' => *depth = depth.saturating_sub(1),
        _ => return false,
    }
    true
}

fn strip_balanced_outer_parens(mut s: &str) -> &str {
    loop {
        let t = s.trim();
        let bytes = t.as_bytes();
        if bytes.len() < 2 || bytes[0] != b'(' || bytes[bytes.len() - 1] != b')' {
            return t;
        }
        let (mut depth, mut quote, mut ok) = (0usize, 0u8, true);
        for (idx, &b) in bytes.iter().enumerate() {
            let _ = step_expr_delims(b, &mut depth, &mut quote);
            if quote == 0 && b == b')' && depth == 0 && idx + 1 < bytes.len() {
                ok = false;
                break;
            }
        }
        if ok && depth == 0 {
            s = &t[1..t.len() - 1];
        } else {
            return t;
        }
    }
}

fn split_top_level_binop<'a>(expr: &'a str, op: &[u8; 2]) -> Vec<&'a str> {
    let bytes = expr.as_bytes();
    let (mut parts, mut start, mut depth, mut quote, mut i) = (Vec::new(), 0, 0usize, 0u8, 0);
    while i < bytes.len() {
        if !step_expr_delims(bytes[i], &mut depth, &mut quote)
            && depth == 0
            && i + 1 < bytes.len()
            && &bytes[i..i + 2] == op
        {
            parts.push(expr[start..i].trim());
            i += 2;
            start = i;
            continue;
        }
        i += 1;
    }
    parts.push(expr[start..].trim());
    parts
}

fn unwrap_gh_expr(if_expr: &str) -> Option<&str> {
    let inner = if_expr.trim();
    if inner.is_empty() {
        return None;
    }
    if let Some(rest) = inner.strip_prefix("${{").and_then(|s| s.strip_suffix("}}")) {
        if contains_unquoted_gh_expr_delim(rest) {
            return None;
        }
        Some(rest.trim())
    } else if contains_unquoted_gh_expr_delim(inner) {
        None
    } else {
        Some(inner)
    }
}

fn normalize_gh_atom(atom: &str) -> String {
    atom.chars()
        .filter(|c| !c.is_ascii_whitespace())
        .map(|c| {
            if c == '"' {
                '\''
            } else {
                c.to_ascii_lowercase()
            }
        })
        .collect()
}

/// Evaluates whether a GitHub Actions boolean `if:` expression guarantees `atom_ok` across every
/// logical `||` disjunct (requiring at least one `&&` conjunct in each disjunct to satisfy
/// `atom_ok` after whitespace removal, lowercasing, and `"` -> `'` normalization).
///
/// Fails closed (`false`) on partial `${{ }}` string interpolations (such as
/// `${{ always() }} && runner.os == 'Linux'`), which GitHub Actions evaluates as non-empty truthy
/// strings rather than boolean expressions.
pub fn gh_expr_guarantees(if_expr: &str, atom_ok: fn(&str) -> bool) -> bool {
    fn eval(expr: &str, atom_ok: fn(&str) -> bool) -> bool {
        let trimmed = strip_balanced_outer_parens(expr);
        if trimmed.is_empty() {
            return false;
        }
        let disjuncts = split_top_level_binop(trimmed, b"||");
        if disjuncts.len() > 1 {
            return disjuncts.iter().all(|d| eval(d, atom_ok));
        }
        let conjuncts = split_top_level_binop(trimmed, b"&&");
        if conjuncts.len() > 1 {
            return conjuncts.iter().any(|c| eval(c, atom_ok));
        }
        atom_ok(&normalize_gh_atom(trimmed))
    }
    let Some(body) = unwrap_gh_expr(if_expr) else {
        return false;
    };
    eval(body, atom_ok)
}

/// Evaluates a GitHub Actions boolean `if:` expression (`||`, `&&`, unary `!`, and balanced
/// parentheses) against `atom_val`, returning `None` on empty expressions or partial `${{ }}`
/// string interpolations.
pub fn gh_expr_eval(if_expr: &str, atom_val: &dyn Fn(&str) -> bool) -> Option<bool> {
    fn eval(expr: &str, atom_val: &dyn Fn(&str) -> bool) -> Option<bool> {
        let trimmed = strip_balanced_outer_parens(expr);
        if trimmed.is_empty() {
            return None;
        }
        let disjuncts = split_top_level_binop(trimmed, b"||");
        if disjuncts.len() > 1 {
            let mut acc = false;
            for d in disjuncts {
                acc |= eval(d, atom_val)?;
            }
            return Some(acc);
        }
        let conjuncts = split_top_level_binop(trimmed, b"&&");
        if conjuncts.len() > 1 {
            let mut acc = true;
            for c in conjuncts {
                acc &= eval(c, atom_val)?;
            }
            return Some(acc);
        }
        if let Some(rest) = trimmed.strip_prefix('!') {
            return Some(!eval(rest, atom_val)?);
        }
        Some(atom_val(&normalize_gh_atom(trimmed)))
    }
    eval(unwrap_gh_expr(if_expr)?, atom_val)
}

/// Parsed step metadata inside a GitHub Actions workflow job.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct ParsedWorkflowStep {
    /// 1-based line number of the `- ` step header.
    pub line: usize,
    /// Optional unquoted `name:` scalar.
    pub name: Option<String>,
    /// Optional unquoted `uses:` action reference.
    pub uses: Option<String>,
    /// Optional `if:` expression (including folded/literal block scalars).
    pub if_expr: Option<String>,
    /// Optional lowercased `shell:` value.
    pub shell: Option<String>,
    /// Whether this step contains a `run:` command.
    pub has_run: bool,
    /// Captured `run:` script content (inline or block scalar) for structural step assertions.
    pub run_body: String,
}

/// Parsed job metadata inside a GitHub Actions workflow file.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct ParsedWorkflowJob {
    /// Job identifier under `jobs:`.
    pub id: String,
    /// Optional job-level `if:` expression.
    pub if_expr: Option<String>,
    /// Whether this job declares an explicit `permissions:` key.
    pub has_permissions: bool,
    /// Whether `runs-on:` directly names a Windows runner.
    pub runs_on_has_windows: bool,
    /// Whether `runs-on:` directly names a macOS runner.
    pub runs_on_has_macos: bool,
    /// Whether `runs-on:` references a `matrix.*` / `matrix[*]` expression.
    pub runs_on_uses_matrix: bool,
    /// Whether the `strategy:` block references a Windows runner.
    pub matrix_has_windows: bool,
    /// Whether the `strategy:` block references a macOS runner.
    pub matrix_has_macos: bool,
    /// Optional job-level `defaults.run.shell` value (lowercased).
    pub job_default_shell: Option<String>,
    /// Ordered list of steps under `steps:`.
    pub steps: Vec<ParsedWorkflowStep>,
}

/// Parsed top-level GitHub Actions workflow structure.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct ParsedWorkflow {
    /// Whether the workflow declares a top-level `permissions:` key.
    pub has_top_level_permissions: bool,
    /// Optional workflow-level `defaults.run.shell` value (lowercased).
    pub default_shell: Option<String>,
    /// Ordered list of jobs under `jobs:`.
    pub jobs: Vec<ParsedWorkflowJob>,
}

#[derive(Clone, Copy)]
enum WfBlockTarget {
    Skip,
    JobIf,
    JobRunsOn,
    StepIf,
    StepRun,
}

fn scan_runner_expr_flags(
    clean_line: &str,
    has_windows: &mut bool,
    has_macos: &mut bool,
    uses_matrix: Option<&mut bool>,
) {
    let low = clean_line.to_ascii_lowercase();
    *has_windows |= low.contains("windows");
    *has_macos |= low.contains("macos");
    if let Some(um) = uses_matrix {
        *um |= low.contains("matrix.") || low.contains("matrix[");
    }
}

enum WfJobSection {
    None,
    RunsOnList,
    Strategy,
    Defaults(Option<usize>),
    Steps(Option<usize>, Option<usize>),
}

fn set_non_empty(slot: &mut Option<String>, val: String) {
    if !val.is_empty() {
        *slot = Some(val);
    }
}

fn scan_wf_defaults_shell(
    trimmed: &str,
    indent: usize,
    run_indent: &mut Option<usize>,
    out_shell: &mut Option<String>,
    block_scalar: &mut Option<(usize, WfBlockTarget)>,
) {
    let Some((key, val_part)) = split_yaml_mapping_entry(trimmed) else {
        return;
    };
    let clean_val = strip_yaml_inline_comment(val_part).trim();
    if is_yaml_block_scalar_header(val_part) {
        *block_scalar = Some((indent, WfBlockTarget::Skip));
    } else if key == "run" && clean_val.is_empty() {
        *run_indent = Some(indent);
    } else if let Some(run_ind) = *run_indent {
        if indent <= run_ind {
            *run_indent = None;
        } else if key == "shell" {
            set_non_empty(
                out_shell,
                unquote_yaml_scalar(val_part).to_ascii_lowercase(),
            );
        }
    }
}

fn apply_wf_step_kv(
    step: &mut ParsedWorkflowStep,
    key: &str,
    val_part: &str,
    key_indent: usize,
    block_scalar: &mut Option<(usize, WfBlockTarget)>,
) {
    let is_block = is_yaml_block_scalar_header(val_part);
    match key {
        "name" if !is_block => set_non_empty(&mut step.name, unquote_yaml_scalar(val_part)),
        "uses" if !is_block => set_non_empty(&mut step.uses, unquote_yaml_scalar(val_part)),
        "if" if is_block => {
            step.if_expr = Some(String::new());
            *block_scalar = Some((key_indent, WfBlockTarget::StepIf));
        }
        "if" => set_non_empty(&mut step.if_expr, unquote_yaml_scalar(val_part)),
        "shell" if !is_block => {
            set_non_empty(
                &mut step.shell,
                unquote_yaml_scalar(val_part).to_ascii_lowercase(),
            );
        }
        "run" => {
            step.has_run = true;
            if is_block {
                *block_scalar = Some((key_indent, WfBlockTarget::StepRun));
            } else {
                step.run_body = unquote_yaml_scalar(val_part);
            }
        }
        _ if is_block => *block_scalar = Some((key_indent, WfBlockTarget::Skip)),
        _ => {}
    }
}

/// Parses workflow-level `permissions`/`defaults.run.shell` and per-job `if`/`permissions`/
/// `runs-on`/`strategy`/`defaults`/`steps` metadata from a GitHub Actions workflow YAML file,
/// safely handling trailing comments, bare `-` steps, dynamic job indentation, and literal/folded
/// block scalar bodies.
pub fn parse_workflow_yaml(yaml: &str) -> ParsedWorkflow {
    let (mut out, mut top_defaults_run, mut in_jobs) = (ParsedWorkflow::default(), None, false);
    let (mut current_job, mut jobs_child_indent, mut job_key_indent) =
        (None::<ParsedWorkflowJob>, None::<usize>, None::<usize>);
    let (mut section, mut block_scalar) = (WfJobSection::None, None::<(usize, WfBlockTarget)>);

    for (idx, raw_line) in yaml.lines().enumerate() {
        let (lineno, trimmed) = (idx + 1, raw_line.trim());
        let indent = raw_line.bytes().take_while(|&b| b == b' ').count();

        if let Some((parent_indent, target)) = block_scalar {
            if trimmed.is_empty() {
                continue;
            }
            if indent > parent_indent {
                match target {
                    WfBlockTarget::JobIf => {
                        if let Some(job) = current_job.as_mut() {
                            let buf = job.if_expr.get_or_insert_with(String::new);
                            if !buf.is_empty() {
                                buf.push(' ');
                            }
                            buf.push_str(trimmed);
                        }
                    }
                    WfBlockTarget::JobRunsOn => {
                        if let Some(job) = current_job.as_mut() {
                            scan_runner_expr_flags(
                                trimmed,
                                &mut job.runs_on_has_windows,
                                &mut job.runs_on_has_macos,
                                Some(&mut job.runs_on_uses_matrix),
                            );
                        }
                    }
                    WfBlockTarget::StepIf => {
                        if let Some(step) = current_job.as_mut().and_then(|j| j.steps.last_mut()) {
                            let buf = step.if_expr.get_or_insert_with(String::new);
                            if !buf.is_empty() {
                                buf.push(' ');
                            }
                            buf.push_str(trimmed);
                        }
                    }
                    WfBlockTarget::StepRun => {
                        if let Some(step) = current_job.as_mut().and_then(|j| j.steps.last_mut()) {
                            if !step.run_body.is_empty() {
                                step.run_body.push('\n');
                            }
                            step.run_body.push_str(trimmed);
                        }
                    }
                    WfBlockTarget::Skip => {}
                }
                continue;
            }
            block_scalar = None;
        }
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }

        if indent == 0 {
            if let Some(job) = current_job.take() {
                out.jobs.push(job);
            }
            (
                top_defaults_run,
                in_jobs,
                jobs_child_indent,
                job_key_indent,
                section,
            ) = (None, false, None, None, WfJobSection::None);
            if let Some((key, val_part)) = split_yaml_mapping_entry(trimmed) {
                let clean_val = strip_yaml_inline_comment(val_part).trim();
                if is_yaml_block_scalar_header(val_part) {
                    block_scalar = Some((0, WfBlockTarget::Skip));
                } else if key == "permissions" {
                    out.has_top_level_permissions = true;
                } else if key == "defaults" && clean_val.is_empty() {
                    top_defaults_run = Some(None);
                } else if key == "jobs" && clean_val.is_empty() {
                    in_jobs = true;
                }
            }
            continue;
        }

        if let Some(run_ind) = top_defaults_run.as_mut() {
            scan_wf_defaults_shell(
                trimmed,
                indent,
                run_ind,
                &mut out.default_shell,
                &mut block_scalar,
            );
            continue;
        }
        if !in_jobs {
            continue;
        }

        let expected_job_indent = *jobs_child_indent.get_or_insert(indent);
        if indent == expected_job_indent
            && !trimmed.starts_with("- ")
            && let Some((job_id, val_part)) = split_yaml_mapping_entry(trimmed)
            && strip_yaml_inline_comment(val_part).trim().is_empty()
            && !job_id.is_empty()
            && job_id
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
        {
            if let Some(job) = current_job.take() {
                out.jobs.push(job);
            }
            current_job = Some(ParsedWorkflowJob {
                id: job_id.to_string(),
                ..ParsedWorkflowJob::default()
            });
            (job_key_indent, section) = (None, WfJobSection::None);
            continue;
        }

        let Some(job) = current_job.as_mut() else {
            continue;
        };
        if indent == *job_key_indent.get_or_insert(indent) && !trimmed.starts_with("- ") {
            section = WfJobSection::None;
            if let Some((key, val_part)) = split_yaml_mapping_entry(trimmed) {
                let is_block = is_yaml_block_scalar_header(val_part);
                let clean_val = strip_yaml_inline_comment(val_part).trim();
                match key {
                    "permissions" => job.has_permissions = true,
                    "if" if is_block => {
                        job.if_expr = Some(String::new());
                        block_scalar = Some((indent, WfBlockTarget::JobIf));
                    }
                    "if" => set_non_empty(&mut job.if_expr, unquote_yaml_scalar(val_part)),
                    "runs-on" if is_block => {
                        block_scalar = Some((indent, WfBlockTarget::JobRunsOn));
                    }
                    "runs-on" => {
                        if clean_val.is_empty() {
                            section = WfJobSection::RunsOnList;
                        } else {
                            scan_runner_expr_flags(
                                clean_val,
                                &mut job.runs_on_has_windows,
                                &mut job.runs_on_has_macos,
                                Some(&mut job.runs_on_uses_matrix),
                            );
                        }
                    }
                    "strategy" if !is_block => {
                        if !clean_val.is_empty() {
                            scan_runner_expr_flags(
                                clean_val,
                                &mut job.matrix_has_windows,
                                &mut job.matrix_has_macos,
                                None,
                            );
                        }
                        section = WfJobSection::Strategy;
                    }
                    "defaults" => section = WfJobSection::Defaults(None),
                    "steps" => section = WfJobSection::Steps(None, None),
                    _ if is_block => block_scalar = Some((indent, WfBlockTarget::Skip)),
                    _ => {}
                }
            }
            continue;
        }

        match &mut section {
            WfJobSection::None => {}
            WfJobSection::RunsOnList => {
                scan_runner_expr_flags(
                    strip_yaml_inline_comment(trimmed),
                    &mut job.runs_on_has_windows,
                    &mut job.runs_on_has_macos,
                    Some(&mut job.runs_on_uses_matrix),
                );
            }
            WfJobSection::Strategy => {
                scan_runner_expr_flags(
                    strip_yaml_inline_comment(trimmed),
                    &mut job.matrix_has_windows,
                    &mut job.matrix_has_macos,
                    None,
                );
            }
            WfJobSection::Defaults(run_ind) => {
                scan_wf_defaults_shell(
                    trimmed,
                    indent,
                    run_ind,
                    &mut job.job_default_shell,
                    &mut block_scalar,
                );
            }
            WfJobSection::Steps(item_indent, key_indent) => {
                if (trimmed == "-" || trimmed.starts_with("- "))
                    && indent == *item_indent.get_or_insert(indent)
                {
                    let mut step = ParsedWorkflowStep {
                        line: lineno,
                        ..ParsedWorkflowStep::default()
                    };
                    if trimmed == "-" {
                        *key_indent = None;
                    } else if let Some(after_dash) = trimmed.strip_prefix('-') {
                        let spaces = after_dash.bytes().take_while(|&b| b == b' ').count();
                        let key_col = indent + 1 + spaces;
                        *key_indent = Some(key_col);
                        if let Some((k, v)) = split_yaml_mapping_entry(&after_dash[spaces..]) {
                            apply_wf_step_kv(&mut step, k, v, key_col, &mut block_scalar);
                        }
                    }
                    job.steps.push(step);
                } else if let Some(item_ind) = *item_indent
                    && indent > item_ind
                    && let Some(step) = job.steps.last_mut()
                    && let Some((k, v)) = split_yaml_mapping_entry(trimmed)
                {
                    if indent == *key_indent.get_or_insert(indent) {
                        apply_wf_step_kv(step, k, v, indent, &mut block_scalar);
                    } else if is_yaml_block_scalar_header(v) {
                        block_scalar = Some((indent, WfBlockTarget::Skip));
                    }
                }
            }
        }
    }
    if let Some(job) = current_job.take() {
        out.jobs.push(job);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn workflow_yaml_parser_and_gh_expr_guarantees_handle_traps_and_partial_interpolation() {
        let is_linux = |norm: &str| norm == "runner.os=='linux'";

        assert!(gh_expr_guarantees("runner.os == 'Linux'", is_linux));
        assert!(gh_expr_guarantees(
            "${{ runner.os == 'Linux' && github.event_name == 'push' }}",
            is_linux
        ));
        assert!(gh_expr_guarantees(
            "(runner.os == 'Linux' && a) || (b && runner.os == 'Linux')",
            is_linux
        ));
        assert!(!gh_expr_guarantees(
            "runner.os == 'Linux' || github.event_name == 'workflow_dispatch'",
            is_linux
        ));

        assert!(!gh_expr_guarantees(
            "${{ always() }} && runner.os == 'Linux'",
            is_linux
        ));
        assert!(!gh_expr_guarantees(
            "${{ always() }} && ${{ runner.os == 'Linux' }}",
            is_linux
        ));
        assert!(!gh_expr_guarantees(
            "runner.os == 'Linux' && ${{ true }}",
            is_linux
        ));
        assert!(gh_expr_guarantees("'Linux' == 'Linux'", |n| n == "'linux'=='linux'"));

        assert_eq!(
            strip_yaml_inline_comment("Don't # comment: invalid"),
            "Don't"
        );
        assert_eq!(
            strip_yaml_inline_comment("'it''s # inside' # real comment"),
            "'it''s # inside'"
        );

        let wf = parse_workflow_yaml(concat!(
            "defaults: # top\n",
            "  run: # defaults run\n",
            "    shell: bash\n",
            "jobs: # four-space jobs\n",
            "    build_win: # job comment\n",
            "        permissions:\n",
            "          contents: read\n",
            "        runs-on: windows-latest\n",
            "        steps:\n",
            "          -\n",
            "            name: 'Step''s Name'\n",
            "            if: 'runner.os == ''Linux'''\n",
            "            shell: pwsh\n",
            "            run: |\n",
            "              echo hello\n",
        ));
        assert!(!wf.has_top_level_permissions);
        assert_eq!(wf.default_shell.as_deref(), Some("bash"));
        assert_eq!(wf.jobs.len(), 1);
        let j = &wf.jobs[0];
        assert_eq!(j.id, "build_win");
        assert!(j.has_permissions);
        assert!(j.runs_on_has_windows);
        assert_eq!(j.steps.len(), 1);
        assert_eq!(j.steps[0].name.as_deref(), Some("Step's Name"));
        assert_eq!(j.steps[0].if_expr.as_deref(), Some("runner.os == 'Linux'"));
        assert_eq!(j.steps[0].shell.as_deref(), Some("pwsh"));
        assert!(j.steps[0].has_run);
        assert!(j.steps[0].run_body.contains("echo hello"));
        assert!(gh_expr_guarantees(
            j.steps[0].if_expr.as_deref().unwrap_or(""),
            is_linux
        ));

        // Verify `gh_expr_eval` unary `!`, `&&`/`||`, and runner/uses parsing on macOS + block scalars.
        assert_eq!(
            gh_expr_eval("!cancelled() && (a || b)", &|tok| tok == "b"),
            Some(true)
        );
        assert_eq!(
            gh_expr_eval("!cancelled() && (a || b)", &|tok| tok == "cancelled()"
                || tok == "b"),
            Some(false)
        );
        assert_eq!(gh_expr_eval("${{ always() }} && a", &|_| true), None);

        let mac_wf = parse_workflow_yaml(concat!(
            "jobs:\n",
            "  block_mac:\n",
            "    runs-on: >-\n",
            "      macOS-15\n",
            "    steps:\n",
            "      - uses: actions/checkout@11bd71901bbe5b1630ceea73d27597364c9af683\n",
            "  inline_strat:\n",
            "    strategy: { matrix: { runner: [ubuntu-latest, macos-14] } }\n",
            "    runs-on: ${{ matrix['runner'] }}\n",
            "    steps:\n",
            "      - run: echo ok\n",
        ));
        assert_eq!(mac_wf.jobs.len(), 2);
        assert!(mac_wf.jobs[0].runs_on_has_macos);
        assert_eq!(
            mac_wf.jobs[0].steps[0].uses.as_deref(),
            Some("actions/checkout@11bd71901bbe5b1630ceea73d27597364c9af683")
        );
        assert!(mac_wf.jobs[1].runs_on_uses_matrix);
        assert!(mac_wf.jobs[1].matrix_has_macos);
    }
}
