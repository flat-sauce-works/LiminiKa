// name: xtask/src/main.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Zero-dependency Rust `xtask` CLI for LiminiKa `Envelope Axioms` (`EA-01..EA-05`), single-ledger
//! `invariants.rs` hardcoded-literal checks, domain-agnostic purity gates, standing Shadow
//! verification (`--verify-shadow`, `--ci-local`), `--perf-radar`, map generation, and hygiene.

#![forbid(unsafe_code)]
#![deny(missing_docs)]

mod ci_local;
mod cpp_check;
mod envelope;
mod fix;
mod gates;
mod perf_radar;
mod render;
mod scanner;
mod verify_shadow;

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};

use crate::ci_local::CiLocalOptions;
use crate::cpp_check::CppCheckMode;
use crate::envelope::{
    ABI_MANIFEST_REL_PATH, ALLOWLIST_MAP_REL_PATH, ARCHITECTURE_MAP_REL_PATH,
    BOUNDARY_CELL_MAP_REL_PATH, DESIGN_RATIONALE_REL_PATH, EXCISION_MAP_REL_PATH,
    UNIX_CHECK_TARGET, VERIFICATION_MAP_REL_PATH, WORKSPACE_CRATES,
};
use crate::fix::FixMode;

#[derive(Default)]
struct CliArgs {
    check: bool,
    check_crate: Option<String>,
    check_copyleft: bool,
    check_cpp: Option<CppCheckMode>,
    check_unix: bool,
    check_toolchains: bool,
    update_stable: bool,
    ci_local: bool,
    verify_shadow: bool,
    perf_radar: bool,
    avx2: bool,
    allow_approved_delta: bool,
    fast: bool,
    sync_maps: bool,
    verify_diff: bool,
    verify_diff_base: Option<String>,
    full: bool,
    skip_deny: bool,
    eval: bool,
    bench: bool,
    cuda: bool,
    dry_run: bool,
    fix: bool,
    hotspots: bool,
    mermaid_workspace: bool,
    verification_map: bool,
    excision_map: bool,
    boundary_cell_map: bool,
    allowlist_map: bool,
    abi_manifest: bool,
    why_locus: Option<String>,
    audit_dead: bool,
    with_rustc: bool,
    render_benchmarks: Option<(PathBuf, PathBuf)>,
    check_benchmarks: Option<(PathBuf, PathBuf)>,
    bench_id: Option<String>,
    output: Option<PathBuf>,
    help: bool,
}

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("xtask crate must reside directly under workspace root")
        .to_path_buf()
}

fn print_help() {
    println!(
        "Usage: cargo xtask [OPTIONS]\n\
         \n\
         Verify LiminiKa unidirectional layer DAG, single-ledger invariants.rs magic-number\n\
         prohibition, #![no_std]/zero-float/domain-agnostic purity gates, and repository hygiene.\n\
         \n\
         Options:\n\
           --check              Verify active workspace crates & verification envelope (default).\n\
           --check-crate <NAME> Run targeted passport, DAG, purity, unsafe, and integrity checks\n\
                                on a single workspace crate (by package name, ident, or dir).\n\
           --check-copyleft     Run repository-wide copyleft / non-permissive license scan.\n\
           --check-cpp[=MODE]   Optional read-only C11/C++20 syntax & header parity check (`native` or `wsl`).\n\
           --check-unix         Run locked cross-target Clippy & rustdoc for `x86_64-unknown-linux-gnu`.\n\
           --check-toolchains   Print active `+stable` version and run locked MSRV & wasm32 checks\n\
                                (MSRV read dynamically from root `Cargo.toml`; opt-in only).\n\
           --update-stable      Only with `--check-toolchains`: run `rustup update stable` first\n\
                                (never bare `rustup update`, preserving pinned MSRV/Miri).\n\
           --ci-local           Run strict native local CI suite including `--release` Shadow verification\n\
                                (combine with `--full`, `--skip-deny`, `--bench`, `--eval`, `--cuda`).\n\
           --verify-shadow      Run standing 6-step `--locked --release` Shadow real-machine & 32-seed\n\
                                dynamic conformance suite (also run unconditionally by `--ci-local`).\n\
           --perf-radar         Run 1-warmup + 5-sample Release latency radar (`--avx2`, `--allow-approved-delta`).\n\
           --avx2               Use `-C target-feature=+avx2,+fma` in `target/perf-radar-avx2`.\n\
           --allow-approved-delta\n\
                                Allow `+15%` / `+15 ns` delta in `--perf-radar` while staying `< 100.0 ns`.\n\
           --fast               Run `< 10 s` Fast Inner Loop (envelope + fmt + workspace check).\n\
           --sync-maps          Regenerate all 5 maps under `docs/maps/`, `design_rationale.md` sentinel,\n\
                                and `ffi/abi_manifest.json`.\n\
           --verify-diff [REF]  Select and run verification gates from Git diff (supports `--dry-run`).\n\
           --full               Include 5x `zero_alloc`, 4-crate Miri, and CMake/CTest in `--ci-local`.\n\
           --skip-deny          Skip `cargo deny` inside `--ci-local`.\n\
           --bench              Include Release `liminika-bench` tests & `validate-packs` in `--ci-local`.\n\
           --eval               Include `archive/eval/candle_eval` & Release `liminika-bench` in `--ci-local`.\n\
           --cuda               Include CUDA Clippy on `archive/eval/candle_eval` inside `--ci-local`.\n\
           --dry-run            Print `--verify-diff` plan without executing commands.\n\
           --fix                Normalize LF line endings, two-line SPDX headers, and formatting\n\
                                (combine with `--check` for read-only LF & header verification).\n\
           --hotspots           Print active workspace production LOC & Git churn hotspots.\n\
           --mermaid-workspace  Emit Mermaid flowchart TD of active workspace crates.\n\
           --verification-map   Emit `VERIFICATION_MAP.md` from the Static Verification Envelope.\n\
           --excision-map       Emit `EXCISION_MAP.md` from the Topological Excision Ledger.\n\
           --boundary-cell-map  Emit `BOUNDARY_CELL_MAP.md` from the BoundaryCell Ledger.\n\
           --allowlist-map      Emit `ALLOWLIST_MAP.md` from static & semantic allowlist ledgers.\n\
           --abi-manifest       Emit `ffi/abi_manifest.json` static C-ABI contract IR.\n\
           --why-locus <QUERY>  Reverse-lookup excised symbols, offsets, or files by locus/token.\n\
           --audit-dead         Run non-blocking 3-bucket zero-consumer `pub` export audit\n\
                                (combine with `--with-rustc` for compiler dead-code diagnostics).\n\
           --with-rustc         Include `RUSTFLAGS=\"-W unreachable-pub -W dead-code\"` in `--audit-dead`.\n\
           --render-benchmarks <JSON> <MD>\n\
                                Write-only splice of JSON benchmark results between matching\n\
                                `AUTO_BENCH` sentinels in `<MD>` (preserves Boundary History).\n\
           --check-benchmarks <JSON> <MD>\n\
                                Verify `<MD>` `AUTO_BENCH` sentinel matches `<JSON>` verbatim.\n\
           --bench-id <ID>      Optional sentinel ID override for `--render/check-benchmarks`.\n\
           --output <PATH>      Optional output path for `--mermaid-workspace` / `--verification-map`.\n\
           -h, --help           Show this help message."
    );
}

fn parse_args<I: IntoIterator<Item = String>>(iter: I) -> Result<CliArgs, String> {
    let mut args = CliArgs::default();
    let mut it = iter.into_iter().peekable();
    let next_req = |it: &mut std::iter::Peekable<_>, msg: &str| -> Result<String, String> {
        it.next().ok_or_else(|| msg.to_string())
    };
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--check" => args.check = true,
            "--check-crate" => {
                args.check_crate =
                    Some(next_req(&mut it, "missing crate name for `--check-crate`")?);
            }
            "--check-copyleft" => args.check_copyleft = true,
            "--fix" => args.fix = true,
            "--check-cpp" | "--check-cpp=native" => args.check_cpp = Some(CppCheckMode::Native),
            "--check-cpp=wsl" => args.check_cpp = Some(CppCheckMode::Wsl),
            s if s.starts_with("--check-cpp=") => {
                return Err(format!(
                    "invalid value for `--check-cpp`: `{s}` (expected `--check-cpp` or `--check-cpp=wsl`)"
                ));
            }
            "--check-unix" => args.check_unix = true,
            "--check-toolchains" => args.check_toolchains = true,
            "--update-stable" => args.update_stable = true,
            "--ci-local" => args.ci_local = true,
            "--verify-shadow" => args.verify_shadow = true,
            "--perf-radar" => args.perf_radar = true,
            "--avx2" => args.avx2 = true,
            "--allow-approved-delta" => args.allow_approved_delta = true,
            "--fast" => args.fast = true,
            "--sync-maps" => args.sync_maps = true,
            "--verify-diff" => {
                args.verify_diff = true;
                if it.peek().is_some_and(|next| !next.starts_with('-')) {
                    args.verify_diff_base = it.next();
                }
            }
            "--full" => args.full = true,
            "--skip-deny" => args.skip_deny = true,
            "--bench" => args.bench = true,
            "--eval" => args.eval = true,
            "--cuda" => args.cuda = true,
            "--dry-run" => args.dry_run = true,
            "--hotspots" => args.hotspots = true,
            "--mermaid-workspace" => args.mermaid_workspace = true,
            "--verification-map" => args.verification_map = true,
            "--excision-map" => args.excision_map = true,
            "--boundary-cell-map" => args.boundary_cell_map = true,
            "--allowlist-map" => args.allowlist_map = true,
            "--abi-manifest" => args.abi_manifest = true,
            "--why-locus" => {
                args.why_locus = Some(next_req(&mut it, "missing query for `--why-locus`")?);
            }
            "--audit-dead" => args.audit_dead = true,
            "--with-rustc" => args.with_rustc = true,
            "--render-benchmarks" => {
                let j = next_req(&mut it, "missing `<JSON>` path for `--render-benchmarks`")?;
                let m = next_req(&mut it, "missing `<MD>` path for `--render-benchmarks`")?;
                args.render_benchmarks = Some((PathBuf::from(j), PathBuf::from(m)));
            }
            "--check-benchmarks" => {
                let j = next_req(&mut it, "missing `<JSON>` path for `--check-benchmarks`")?;
                let m = next_req(&mut it, "missing `<MD>` path for `--check-benchmarks`")?;
                args.check_benchmarks = Some((PathBuf::from(j), PathBuf::from(m)));
            }
            "--bench-id" => {
                args.bench_id = Some(next_req(&mut it, "missing value for `--bench-id`")?);
            }
            "--output" => {
                args.output = Some(PathBuf::from(next_req(
                    &mut it,
                    "missing value for `--output`",
                )?));
            }
            "-h" | "--help" => args.help = true,
            other => return Err(format!("unknown argument `{other}` (use `--help`)")),
        }
    }
    if args.update_stable && !args.check_toolchains {
        return Err(
            "`--update-stable` requires `--check-toolchains` (explicit opt-in only)".to_string(),
        );
    }
    if !args.help
        && !(args.check
            || args.check_crate.is_some()
            || args.check_copyleft
            || args.fix
            || args.check_cpp.is_some()
            || args.check_unix
            || args.check_toolchains
            || args.ci_local
            || args.verify_shadow
            || args.perf_radar
            || args.fast
            || args.sync_maps
            || args.verify_diff
            || args.hotspots
            || args.mermaid_workspace
            || args.verification_map
            || args.excision_map
            || args.boundary_cell_map
            || args.allowlist_map
            || args.abi_manifest
            || args.why_locus.is_some()
            || args.audit_dead
            || args.render_benchmarks.is_some()
            || args.check_benchmarks.is_some())
    {
        args.check = true;
    }
    Ok(args)
}

fn run_unix_clippy_check(root: &Path) -> Result<(), String> {
    let rustup_out = Command::new("rustup")
        .args(["target", "list", "--installed"])
        .current_dir(root)
        .output()
        .map_err(|e| format!("failed to execute `rustup target list --installed`: {e}"))?;
    if !rustup_out.status.success() {
        let stderr = String::from_utf8_lossy(&rustup_out.stderr);
        return Err(format!(
            "`rustup target list --installed` failed (exit {:?}):\n{stderr}",
            rustup_out.status.code()
        ));
    }
    let installed = String::from_utf8_lossy(&rustup_out.stdout);
    let has_target = installed
        .lines()
        .any(|line| line.trim() == UNIX_CHECK_TARGET);
    if !has_target {
        return Err(format!(
            "Rust target `{UNIX_CHECK_TARGET}` is not installed. Run `rustup target add {UNIX_CHECK_TARGET}` first."
        ));
    }

    let cargo = env::var_os("CARGO").unwrap_or_else(|| "cargo".into());
    let steps: &[(&str, bool, &str)] = &[
        (
            "clippy (workspace)",
            false,
            "clippy --locked --workspace --all-targets --all-features -- -D warnings",
        ),
        (
            "clippy (liminika-shadow minimal)",
            false,
            "clippy --locked -p liminika-shadow --no-default-features --all-targets -- -D warnings",
        ),
        (
            "clippy (liminika-llm minimal)",
            false,
            "clippy --locked -p liminika-llm --no-default-features --all-targets -- -D warnings",
        ),
        (
            "clippy (liminika-llama minimal)",
            false,
            "clippy --locked -p liminika-llama --no-default-features --all-targets -- -D warnings",
        ),
        (
            "clippy (liminika-kit minimal)",
            false,
            "clippy --locked -p liminika-kit --no-default-features --all-targets -- -D warnings",
        ),
        (
            "clippy (liminika-kit serve)",
            false,
            "clippy --locked -p liminika-kit --no-default-features --features serve --all-targets -- -D warnings",
        ),
        (
            "clippy (liminika-kit native)",
            false,
            "clippy --locked -p liminika-kit --no-default-features --features native --all-targets -- -D warnings",
        ),
        (
            "clippy (liminika-kit llm)",
            false,
            "clippy --locked -p liminika-kit --no-default-features --features llm --all-targets -- -D warnings",
        ),
        (
            "rustdoc (workspace)",
            true,
            "doc --locked --no-deps --workspace --all-features -j 1",
        ),
        (
            "rustdoc (liminika-shadow minimal)",
            true,
            "doc --locked --no-deps -p liminika-shadow --no-default-features -j 1",
        ),
        (
            "rustdoc (liminika-llm minimal)",
            true,
            "doc --locked --no-deps -p liminika-llm --no-default-features -j 1",
        ),
        (
            "rustdoc (liminika-llama minimal)",
            true,
            "doc --locked --no-deps -p liminika-llama --no-default-features -j 1",
        ),
        (
            "rustdoc (liminika-kit minimal)",
            true,
            "doc --locked --no-deps -p liminika-kit --no-default-features -j 1",
        ),
        (
            "rustdoc (liminika-kit serve)",
            true,
            "doc --locked --no-deps -p liminika-kit --no-default-features --features serve -j 1",
        ),
        (
            "rustdoc (liminika-kit native)",
            true,
            "doc --locked --no-deps -p liminika-kit --no-default-features --features native -j 1",
        ),
        (
            "rustdoc (liminika-kit llm)",
            true,
            "doc --locked --no-deps -p liminika-kit --no-default-features --features llm -j 1",
        ),
    ];
    for &(label, set_rustdocflags, cmd_line) in steps {
        let mut parts = cmd_line.split_ascii_whitespace();
        let sub = parts.next().unwrap_or("");
        let mut cmd = Command::new(&cargo);
        cmd.env_remove("RUSTFLAGS")
            .arg(sub)
            .args(["--target", UNIX_CHECK_TARGET])
            .args(parts)
            .current_dir(root);
        if set_rustdocflags {
            cmd.env("RUSTDOCFLAGS", "-D warnings");
        }
        let status = cmd.status().map_err(|e| {
            format!("failed to execute cargo {label} for `{UNIX_CHECK_TARGET}`: {e}")
        })?;
        if !status.success() {
            return Err(format!(
                "Linux cross-target {label} (`{UNIX_CHECK_TARGET}`) failed (exit {:?})",
                status.code()
            ));
        }
    }

    println!(
        "Linux cross-target clippy + rustdoc passed (`{UNIX_CHECK_TARGET}`, workspace + shadow/llm/kit minimal)."
    );
    Ok(())
}

fn build_stable_update_cmd_args() -> &'static [&'static str] {
    &["update", "stable"]
}

fn build_msrv_check_steps(msrv: &str) -> Vec<(&'static str, Vec<String>)> {
    let tc = format!("+{msrv}");
    let step = |line: &str| -> Vec<String> {
        let mut out = vec![tc.clone(), "check".to_string(), "--locked".to_string()];
        out.extend(line.split_ascii_whitespace().map(str::to_string));
        out.extend(["--target-dir".to_string(), "target/msrv-check".to_string()]);
        out
    };
    let mut wasm_args = step("--target wasm32-unknown-unknown");
    for spec in WORKSPACE_CRATES
        .iter()
        .filter(|c| c.wasm_compatible && !c.wasm_no_default_features)
    {
        wasm_args.extend(["-p".to_string(), spec.pkg_name.to_string()]);
    }
    let mut wasm_min_args = step("--target wasm32-unknown-unknown --no-default-features");
    for spec in WORKSPACE_CRATES
        .iter()
        .filter(|c| c.wasm_compatible && c.wasm_no_default_features)
    {
        wasm_min_args.extend(["-p".to_string(), spec.pkg_name.to_string()]);
    }
    vec![
        (
            "workspace (excl. xtask)",
            step("--workspace --exclude xtask --all-targets --all-features"),
        ),
        ("xtask (isolated)", step("-p xtask --all-targets")),
        (
            "liminika-shadow minimal",
            step("-p liminika-shadow --no-default-features --all-targets"),
        ),
        (
            "liminika-llm minimal",
            step("-p liminika-llm --no-default-features --all-targets"),
        ),
        (
            "liminika-llama minimal",
            step("-p liminika-llama --no-default-features --all-targets"),
        ),
        (
            "liminika-kit minimal",
            step("-p liminika-kit --no-default-features --all-targets"),
        ),
        (
            "liminika-kit native (0 serve/LLM)",
            step("-p liminika-kit --no-default-features --features native --all-targets"),
        ),
        (
            "liminika-kit serve (0 LLM)",
            step("-p liminika-kit --no-default-features --features serve --all-targets"),
        ),
        (
            "liminika-kit llm (pure WASM lowering)",
            step("-p liminika-kit --no-default-features --features llm --all-targets"),
        ),
        ("wasm32-unknown-unknown crates (default)", wasm_args),
        ("wasm32-unknown-unknown crates (minimal)", wasm_min_args),
        (
            "wasm32-unknown-unknown liminika-kit (llm)",
            step(
                "--target wasm32-unknown-unknown -p liminika-kit --no-default-features --features llm",
            ),
        ),
    ]
}

fn run_cmd_stdout(bin: &str, args: &[&str], root: &Path) -> Result<String, String> {
    let out = Command::new(bin)
        .args(args)
        .current_dir(root)
        .output()
        .map_err(|e| format!("failed to execute `{bin} {}`: {e}", args.join(" ")))?;
    if !out.status.success() {
        return Err(format!(
            "`{bin} {}` failed (exit {:?})",
            args.join(" "),
            out.status.code()
        ));
    }
    Ok(String::from_utf8_lossy(&out.stdout).trim().to_string())
}

fn run_check_toolchains(root: &Path, update_stable: bool) -> Result<(), String> {
    let msrv = scanner::read_workspace_msrv(root)?;
    if update_stable {
        println!("[toolchains] Updating stable toolchain (`rustup update stable`)...");
        let status = Command::new("rustup")
            .args(build_stable_update_cmd_args())
            .current_dir(root)
            .status()
            .map_err(|e| format!("failed to execute `rustup update stable`: {e}"))?;
        if !status.success() {
            return Err(format!(
                "`rustup update stable` failed (exit {:?})",
                status.code()
            ));
        }
    }

    let stable_ver = run_cmd_stdout("rustc", &["+stable", "--version"], root)
        .map_err(|_| "active `+stable` toolchain is unavailable".to_string())?;
    println!("[toolchains] stable: {stable_ver}");

    let msrv_tc = format!("+{msrv}");
    let msrv_ver =
        run_cmd_stdout("rustc", &[msrv_tc.as_str(), "--version"], root).map_err(|_| {
            format!(
                "MSRV toolchain `{msrv}` (from root `Cargo.toml`) is not installed.\n  \
             Install it with:\n    \
             rustup toolchain install {msrv} --profile minimal\n    \
             rustup target add wasm32-unknown-unknown --toolchain {msrv}"
            )
        })?;
    println!("[toolchains] MSRV:   {msrv_ver}");

    let targets = run_cmd_stdout(
        "rustup",
        &[
            "target",
            "list",
            "--installed",
            "--toolchain",
            msrv.as_str(),
        ],
        root,
    )
    .unwrap_or_default();
    if !targets
        .lines()
        .any(|l| l.trim() == "wasm32-unknown-unknown")
    {
        return Err(format!(
            "MSRV `{msrv}` is missing target `wasm32-unknown-unknown`.\n  \
             Add it with:\n    \
             rustup target add wasm32-unknown-unknown --toolchain {msrv}"
        ));
    }

    let steps = build_msrv_check_steps(&msrv);
    let step_count = steps.len();
    for (label, step_args) in steps {
        println!("[toolchains] ==> MSRV +{msrv} check: {label}");
        let status = Command::new("cargo")
            .env_remove("RUSTFLAGS")
            .args(&step_args)
            .current_dir(root)
            .status()
            .map_err(|e| format!("failed to execute MSRV `+{msrv}` check ({label}): {e}"))?;
        if !status.success() {
            return Err(format!(
                "MSRV `+{msrv}` check failed on `{label}` (exit {:?})",
                status.code()
            ));
        }
    }

    println!(
        "Toolchain check passed (`{stable_ver}` + MSRV `{msrv_ver}`, {step_count}/{step_count} locked checks)."
    );
    Ok(())
}

fn emit_diagram(
    content: &str,
    output_path: Option<&Path>,
    label: &str,
    printed_any: bool,
) -> Result<bool, String> {
    if let Some(path) = output_path {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).map_err(|e| format!("create dir failed: {e}"))?;
        }
        fs::write(path, content.as_bytes()).map_err(|e| format!("write failed: {e}"))?;
        println!(
            "\nWrote {label} to {}",
            path.to_string_lossy().replace('\\', "/")
        );
        return Ok(printed_any);
    }
    if printed_any {
        println!();
    }
    print!("{content}");
    Ok(true)
}

fn run_fallible<T>(
    res: Result<T, String>,
    exit_code: &mut ExitCode,
    printed_any: &mut bool,
    sep_before: bool,
) {
    if sep_before && *printed_any {
        println!();
    }
    if let Err(err) = res {
        eprintln!("Error: {err}");
        *exit_code = ExitCode::FAILURE;
    }
    *printed_any = true;
}

fn sync_all_maps(root: &Path, printed_any: bool) -> Result<(), String> {
    let tree = scanner::RepoTree::scan(root)
        .map_err(|e| format!("failed to scan repository tree: {e}"))?;
    let abi_json = render::render_abi_manifest_json(root)?;
    let targets = [
        (
            ARCHITECTURE_MAP_REL_PATH,
            render::render_architecture_map_md(root, &tree),
            "architecture map",
        ),
        (
            VERIFICATION_MAP_REL_PATH,
            render::render_verification_map_md(root),
            "verification map",
        ),
        (
            EXCISION_MAP_REL_PATH,
            render::render_excision_map_md(root),
            "excision map",
        ),
        (
            BOUNDARY_CELL_MAP_REL_PATH,
            render::render_boundary_cell_map_md(root),
            "boundary cell map",
        ),
        (
            ALLOWLIST_MAP_REL_PATH,
            render::render_allowlist_map_md(root),
            "allowlist map",
        ),
        (
            ABI_MANIFEST_REL_PATH,
            abi_json,
            "C-ABI contract IR manifest",
        ),
    ];
    for (rel, content, label) in targets {
        emit_diagram(&content, Some(&root.join(rel)), label, printed_any)?;
    }
    if render::sync_design_rationale_sentinel(root)? {
        println!("\nSynced allowlist summary sentinel in {DESIGN_RATIONALE_REL_PATH}");
    }
    Ok(())
}

fn main() -> ExitCode {
    let args = match parse_args(env::args().skip(1)) {
        Ok(parsed) => parsed,
        Err(msg) => {
            eprintln!("Error: {msg}");
            return ExitCode::from(2);
        }
    };
    if args.help {
        print_help();
        return ExitCode::SUCCESS;
    }

    let root = repo_root();
    let mut exit_code = ExitCode::SUCCESS;
    let mut printed_any = false;
    let ci_opts = CiLocalOptions {
        full: args.full,
        skip_deny: args.skip_deny,
        eval: args.eval,
        bench: args.bench,
        cuda: args.cuda,
    };

    if args.fast {
        run_fallible(
            ci_local::run_fast_inner_loop(&root),
            &mut exit_code,
            &mut printed_any,
            false,
        );
    }
    if args.sync_maps {
        if let Err(e) = sync_all_maps(&root, printed_any) {
            eprintln!("Error: {e}");
            return ExitCode::FAILURE;
        }
        printed_any = true;
    }
    if args.ci_local {
        run_fallible(
            ci_local::run_ci_local(&root, ci_opts),
            &mut exit_code,
            &mut printed_any,
            false,
        );
    }
    if args.verify_shadow {
        run_fallible(
            verify_shadow::run_verify_shadow(&root),
            &mut exit_code,
            &mut printed_any,
            true,
        );
    }
    if args.verify_diff {
        run_fallible(
            ci_local::run_verify_diff(
                &root,
                args.verify_diff_base.as_deref(),
                args.dry_run,
                ci_opts,
            ),
            &mut exit_code,
            &mut printed_any,
            true,
        );
    }
    if args.fix {
        let mode = if args.check {
            FixMode::Check
        } else {
            FixMode::Apply
        };
        let res = fix::run_fix(&root, mode).map(|s| {
            if mode == FixMode::Check && !s.violations.is_empty() {
                exit_code = ExitCode::FAILURE;
            }
        });
        run_fallible(res, &mut exit_code, &mut printed_any, false);
    }
    if args.check_copyleft {
        let violations = gates::check_copyleft_keywords(&root);
        if violations.is_empty() {
            println!("No copyleft or non-permissive license keywords detected (0 violations).");
        } else {
            println!("Error: copyleft or non-permissive license keyword detected:");
            for v in violations {
                println!("  {v}");
            }
            exit_code = ExitCode::FAILURE;
        }
        printed_any = true;
    }
    if let Some(ref crate_query) = args.check_crate {
        if printed_any {
            println!();
        }
        match gates::check_single_crate(&root, crate_query) {
            Ok(report) if report.violations.is_empty() => println!(
                "Single-crate check passed: `{}` ({}, role={}, profile={}, 0 violations).",
                report.pkg_name,
                report.dir,
                report.role.as_str(),
                report.envelope_profile.as_str()
            ),
            Ok(report) => {
                println!(
                    "Error: single-crate check failed for `{}` ({} violations):",
                    report.pkg_name,
                    report.violations.len()
                );
                for v in &report.violations {
                    println!("  {v}");
                }
                exit_code = ExitCode::FAILURE;
            }
            Err(err) => {
                eprintln!("Error: {err}");
                exit_code = ExitCode::FAILURE;
            }
        }
        printed_any = true;
    }

    let shared_tree = if (args.check && !args.fix) || args.hotspots || args.mermaid_workspace {
        match scanner::RepoTree::scan(&root) {
            Ok(t) => Some(t),
            Err(e) => {
                eprintln!("Error: failed to scan repository tree: {e}");
                return ExitCode::FAILURE;
            }
        }
    } else {
        None
    };

    if args.check && !args.fix {
        let tree = shared_tree.as_ref().expect("shared_tree scanned for check");
        let mut violations = gates::run_checks_with_tree(&root, tree);
        violations.extend(render::check_all_generated_artifacts_freshness(&root, tree));
        if violations.is_empty() {
            println!(
                "All workspace DAG, zero-external-dep, #![no_std]/zero-float/domain-agnostic \
                 purity, verification envelope, map freshness, and file hygiene gates passed \
                 (0 violations)."
            );
        } else {
            println!("Error: architecture, purity, verification envelope, or hygiene violation:");
            for v in violations {
                println!("  {v}");
            }
            exit_code = ExitCode::FAILURE;
        }
        printed_any = true;
    }
    if let Some(cpp_mode) = args.check_cpp {
        run_fallible(
            cpp_check::run_cpp_checks(&root, cpp_mode),
            &mut exit_code,
            &mut printed_any,
            true,
        );
    }
    if args.perf_radar {
        let opts = perf_radar::PerfRadarOptions {
            avx2: args.avx2,
            allow_approved_delta: args.allow_approved_delta,
        };
        run_fallible(
            perf_radar::run_perf_radar(&root, opts),
            &mut exit_code,
            &mut printed_any,
            true,
        );
    }
    if args.check_unix {
        run_fallible(
            run_unix_clippy_check(&root),
            &mut exit_code,
            &mut printed_any,
            true,
        );
    }
    if args.check_toolchains {
        run_fallible(
            run_check_toolchains(&root, args.update_stable),
            &mut exit_code,
            &mut printed_any,
            true,
        );
    }
    if args.hotspots {
        if printed_any {
            println!();
        }
        print!(
            "{}",
            render::format_hotspots(&root, shared_tree.as_ref().expect("tree"))
        );
        printed_any = true;
    }
    if args.mermaid_workspace {
        let tree = shared_tree
            .as_ref()
            .expect("shared_tree scanned for mermaid");
        let is_md = args
            .output
            .as_deref()
            .and_then(|p| p.extension().and_then(|e| e.to_str()))
            .is_some_and(|ext| ext.eq_ignore_ascii_case("md"));
        let rendered = if is_md {
            render::render_architecture_map_md(&root, tree)
        } else {
            render::render_mermaid_workspace(&root, tree)
        };
        if let Err(e) = emit_diagram(
            &rendered,
            args.output.as_deref(),
            "workspace Mermaid diagram",
            printed_any,
        ) {
            eprintln!("Error: {e}");
            return ExitCode::FAILURE;
        }
        printed_any = true;
    }
    if let Some((ref json_path, ref md_path)) = args.render_benchmarks {
        let res = render::render_benchmarks_file(json_path, md_path, args.bench_id.as_deref()).map(
            |(id, st)| {
                let p = md_path.to_string_lossy().replace('\\', "/");
                match st {
                    render::BenchmarkRenderStatus::Updated => {
                        println!("Rendered benchmark block `{id}` into {p}")
                    }
                    render::BenchmarkRenderStatus::Unchanged => {
                        println!("Benchmark block `{id}` in {p} is already up to date (unchanged).")
                    }
                }
            },
        );
        run_fallible(res, &mut exit_code, &mut printed_any, true);
    }
    if let Some((ref json_path, ref md_path)) = args.check_benchmarks {
        let res =
            render::check_benchmarks_file(json_path, md_path, args.bench_id.as_deref()).map(|id| {
                let p = md_path.to_string_lossy().replace('\\', "/");
                println!("Benchmark freshness passed: `{id}` in {p} matches JSON verbatim.");
            });
        run_fallible(res, &mut exit_code, &mut printed_any, true);
    }
    for (enabled, label, rendered) in [
        (
            args.verification_map,
            "verification envelope map",
            args.verification_map
                .then(|| Ok(render::render_verification_map_md(&root))),
        ),
        (
            args.excision_map,
            "topological excision map",
            args.excision_map
                .then(|| Ok(render::render_excision_map_md(&root))),
        ),
        (
            args.boundary_cell_map,
            "boundary cell map",
            args.boundary_cell_map
                .then(|| Ok(render::render_boundary_cell_map_md(&root))),
        ),
        (
            args.allowlist_map,
            "allowlist map",
            args.allowlist_map
                .then(|| Ok(render::render_allowlist_map_md(&root))),
        ),
        (
            args.abi_manifest,
            "C-ABI contract IR manifest",
            args.abi_manifest
                .then(|| render::render_abi_manifest_json(&root)),
        ),
    ] {
        if enabled && let Some(res) = rendered {
            let content = match res {
                Ok(s) => s,
                Err(e) => {
                    eprintln!("Error: {e}");
                    return ExitCode::FAILURE;
                }
            };
            if let Err(e) = emit_diagram(&content, args.output.as_deref(), label, printed_any) {
                eprintln!("Error: {e}");
                return ExitCode::FAILURE;
            }
            printed_any = true;
        }
    }
    if let Some(ref query) = args.why_locus {
        if printed_any {
            println!();
        }
        print!("{}", gates::query_why_locus(query));
        printed_any = true;
    }
    if args.audit_dead {
        let res = gates::run_dead_audit(&root, args.with_rustc).map(|r| print!("{r}"));
        run_fallible(res, &mut exit_code, &mut printed_any, true);
    }

    exit_code
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scanner_handles_c_strings_raw_strings_nested_comments_and_lifetimes() {
        let src = r####"
// line comment with UTF-8 em-dash — /* unmatched and "quote"
/* outer /* nested */ still comment */
pub fn demo<'a, 'static_like>(x: &'a str) -> (&'static std::ffi::CStr, char) {
    let _c = c"hello \"world\" // not comment";
    let _cr = cr#"raw c string /* not comment */ "#;
    let _br = br##"raw byte #""# string"##;
    let _ch = '\n';
    let _bch = b'x';
    (c"ok", 'a')
}
"####;
        let no_comments = scanner::strip_comments_preserve_lines(src);
        assert!(!no_comments.contains("nested"));
        assert!(no_comments.contains("c\"hello"));
        assert!(no_comments.contains("cr#\"raw c string"));

        let no_literals = scanner::strip_literals_preserve_lines(&no_comments);
        assert!(!no_literals.contains("not comment"));
        assert!(no_literals.contains("'a"));
        assert!(no_literals.contains("'static"));
        assert_eq!(src.lines().count(), no_literals.lines().count());
    }

    #[test]
    fn scanner_blanks_cfg_test_modules_and_strips_attributes_preserving_lines() {
        let src = concat!(
            "#[repr(C, align(64))]\n",
            "pub struct Demo(u8);\n",
            "#[cfg(test)]\n",
            "mod tests {\n",
            "    const MAGIC: u8 = 42;\n",
            "}\n",
            "fn prod_b() {}\n",
        );
        let parsed = scanner::ParsedRustFile::from_source(src.to_string());
        let no_attrs = parsed.prod_code_no_attrs();
        assert!(no_attrs.contains("Demo"));
        assert!(no_attrs.contains("prod_b"));
        assert!(!no_attrs.contains("64"));
        assert!(!no_attrs.contains("42"));
        assert_eq!(src.lines().count(), no_attrs.lines().count());
    }

    #[test]
    fn parse_args_handles_cli_flags() {
        let def = parse_args(Vec::<String>::new()).unwrap();
        assert!(def.check);
        assert!(def.check_cpp.is_none());

        let fix_check = parse_args(vec!["--fix".to_string(), "--check".to_string()]).unwrap();
        assert!(fix_check.fix);
        assert!(fix_check.check);

        let hotspots = parse_args(vec!["--hotspots".to_string()]).unwrap();
        assert!(hotspots.hotspots);
        assert!(!hotspots.check);

        let check_unix = parse_args(vec!["--check-unix".to_string()]).unwrap();
        assert!(check_unix.check_unix);
        assert!(!check_unix.check);

        let ver_map = parse_args(vec!["--verification-map".to_string()]).unwrap();
        assert!(ver_map.verification_map);
        assert!(!ver_map.check);

        let cell_map = parse_args(vec!["--boundary-cell-map".to_string()]).unwrap();
        assert!(cell_map.boundary_cell_map);
        assert!(!cell_map.check);

        let allow_map = parse_args(vec!["--allowlist-map".to_string()]).unwrap();
        assert!(allow_map.allowlist_map);
        assert!(!allow_map.check);

        let abi_man = parse_args(vec!["--abi-manifest".to_string()]).unwrap();
        assert!(abi_man.abi_manifest);
        assert!(!abi_man.check);

        let copyleft = parse_args(vec!["--check-copyleft".to_string()]).unwrap();
        assert!(copyleft.check_copyleft);
        assert!(!copyleft.check);

        let ci_local = parse_args(vec![
            "--ci-local".to_string(),
            "--full".to_string(),
            "--skip-deny".to_string(),
            "--bench".to_string(),
            "--cuda".to_string(),
        ])
        .unwrap();
        assert!(
            ci_local.ci_local
                && ci_local.full
                && ci_local.skip_deny
                && ci_local.bench
                && ci_local.cuda
        );
        assert!(!ci_local.check);

        let vdiff = parse_args(vec![
            "--verify-diff".to_string(),
            "main".to_string(),
            "--dry-run".to_string(),
        ])
        .unwrap();
        assert!(vdiff.verify_diff && vdiff.dry_run);
        assert_eq!(vdiff.verify_diff_base.as_deref(), Some("main"));
        assert!(!vdiff.check);

        let vdiff_no_ref =
            parse_args(vec!["--verify-diff".to_string(), "--dry-run".to_string()]).unwrap();
        assert!(vdiff_no_ref.verify_diff && vdiff_no_ref.dry_run);
        assert!(vdiff_no_ref.verify_diff_base.is_none());

        let check_crate = parse_args(vec![
            "--check-crate".to_string(),
            "liminika-projection".to_string(),
        ])
        .unwrap();
        assert_eq!(
            check_crate.check_crate.as_deref(),
            Some("liminika-projection")
        );
        assert!(!check_crate.check);

        let rbench = parse_args(vec![
            "--render-benchmarks".to_string(),
            "a.json".to_string(),
            "b.md".to_string(),
            "--bench-id".to_string(),
            "demo".to_string(),
        ])
        .unwrap();
        assert!(rbench.render_benchmarks.is_some());
        assert_eq!(rbench.bench_id.as_deref(), Some("demo"));
        assert!(!rbench.check);

        let cbench = parse_args(vec![
            "--check-benchmarks".to_string(),
            "a.json".to_string(),
            "b.md".to_string(),
        ])
        .unwrap();
        assert!(cbench.check_benchmarks.is_some());
        assert!(!cbench.check);

        assert!(parse_args(vec!["--check-crate".to_string()]).is_err());
        assert!(parse_args(vec!["--why-locus".to_string()]).is_err());
        assert!(parse_args(vec!["--check-cpp=bogus".to_string()]).is_err());

        let exc = parse_args(vec!["--excision-map".to_string()]).unwrap();
        assert!(exc.excision_map && !exc.check);
        let why = parse_args(vec![
            "--why-locus".to_string(),
            "PortObservation".to_string(),
        ])
        .unwrap();
        assert_eq!(why.why_locus.as_deref(), Some("PortObservation"));
        assert!(!why.check);
        let dead =
            parse_args(vec!["--audit-dead".to_string(), "--with-rustc".to_string()]).unwrap();
        assert!(dead.audit_dead && dead.with_rustc && !dead.check);

        let tc = parse_args(vec!["--check-toolchains".to_string()]).unwrap();
        assert!(tc.check_toolchains && !tc.update_stable && !tc.check);
        let tc_up = parse_args(vec![
            "--check-toolchains".to_string(),
            "--update-stable".to_string(),
        ])
        .unwrap();
        assert!(tc_up.check_toolchains && tc_up.update_stable && !tc_up.check);
        assert!(
            parse_args(vec!["--update-stable".to_string()]).is_err(),
            "bare --update-stable without --check-toolchains must fail closed"
        );
    }

    #[test]
    fn check_toolchains_command_plans_preserve_pinned_msrv_and_selective_stable_update() {
        // Selective update MUST pass `["update", "stable"]`, never bare `["update"]`.
        let update_args = build_stable_update_cmd_args();
        assert_eq!(update_args, &["update", "stable"]);

        // Dynamic MSRV parsing from TOML works and fails closed on missing/malformed entries.
        assert_eq!(
            scanner::parse_workspace_msrv("[workspace.package]\nrust-version = \"1.100.0\"\n")
                .as_deref(),
            Some("1.100.0")
        );
        assert_eq!(
            scanner::parse_workspace_msrv("[workspace.package]\nrust-version = \"1.100.0-bad\"\n"),
            None
        );

        let steps = build_msrv_check_steps("1.100.0");
        assert_eq!(steps.len(), 12);
        assert!(steps.iter().any(|(_, argv)| {
            argv.windows(3)
                .any(|w| w == ["--no-default-features", "--features", "native"])
        }));
        assert!(steps.iter().any(|(_, argv)| {
            argv.windows(3)
                .any(|w| w == ["--no-default-features", "--features", "llm"])
        }));
        for (label, argv) in &steps {
            assert_eq!(argv[0], "+1.100.0", "step `{label}` must target +1.100.0");
            assert!(
                argv.iter().any(|a| a == "--locked"),
                "step `{label}` must pass --locked"
            );
            assert!(
                argv.windows(2)
                    .any(|w| w[0] == "--target-dir" && w[1] == "target/msrv-check"),
                "step `{label}` must isolate target/msrv-check"
            );
        }
        let expected_wasm = WORKSPACE_CRATES
            .iter()
            .filter(|c| c.wasm_compatible)
            .count();
        let actual_wasm: usize = steps[9..11]
            .iter()
            .map(|(_, argv)| argv.iter().filter(|a| a.as_str() == "-p").count())
            .sum();
        assert_eq!(actual_wasm, expected_wasm);
    }
}
