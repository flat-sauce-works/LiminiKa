// name: xtask/src/envelope/policy.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Declarative repository hygiene ceilings, multi-domain vocabulary guardlists, copyleft
//! prohibition tokens, workspace-wide `#[ignore]` allowlist, and complementary external-tool
//! CI contracts.

/// Maximum production lines of code permitted per source file (`< 2,000`).
pub const MAX_PROD_LOC_PER_FILE: usize = 2000;

/// Hard upper ceiling on total physical lines per active `.rs` file (`<= 2,000`, including
/// inline `#[cfg(test)]` modules, `tests/*.rs`, `xtask/src/`, `fuzz/`, and `candle_eval/`).
pub const MAX_FILE_TOTAL_LINES: usize = 2_000;

/// Advisory reference floor on total physical lines across all workspace integration test files
/// (`*/tests/*.rs` under `WORKSPACE_CRATES`). Informational only — never fails `cargo xtask --check`
/// (per-file [`MAX_FILE_TOTAL_LINES`] = `2,000` remains a strict hard ceiling).
pub const MIN_INTEGRATION_TEST_LINES_FLOOR: usize = 35_500;

/// Advisory reference percentage of root System production LOC for workspace integration tests
/// (`*/tests/*.rs`), floored by [`MIN_INTEGRATION_TEST_LINES_FLOOR`]. Informational only — never
/// fails `cargo xtask --check`.
pub const MAX_INTEGRATION_TEST_LINES_PCT: usize = 50;

/// Hard floor on total production LOC across `xtask/src/`, protecting future System simplification
/// refactors from spurious envelope-budget failures.
pub const MIN_XTASK_PROD_LOC_FLOOR: usize = 25_500;

/// Maximum percentage of root System production LOC permitted for `xtask/src/`,
/// floored by [`MIN_XTASK_PROD_LOC_FLOOR`].
pub const MAX_XTASK_PROD_LOC_PCT: usize = 36;

/// Soft `--hotspots` folding advisory threshold for pure executable production code lines per
/// source file (excluding comments, blank lines, `#[cfg(test)]` blocks, and `#![cfg(test)]`
/// files). Advisory only — never fails `cargo xtask --check`.
pub const ADVISORY_FILE_PROD_CODE_LINES: usize = 1_024;

/// Computes `max(floor, (system_prod_loc * pct) / 100)` using widened `u64` integer arithmetic
/// (`0` floats), failing closed (`None`) when `system_prod_loc == 0` or on overflow.
pub const fn floored_ratio_cap(system_prod_loc: usize, floor: usize, pct: usize) -> Option<usize> {
    if system_prod_loc == 0 {
        return None;
    }
    let Some(scaled) = (system_prod_loc as u64).checked_mul(pct as u64) else {
        return None;
    };
    let ratio_cap_u64 = scaled / 100;
    if ratio_cap_u64 > usize::MAX as u64 {
        return None;
    }
    let ratio_cap = ratio_cap_u64 as usize;
    if ratio_cap > floor {
        Some(ratio_cap)
    } else {
        Some(floor)
    }
}

/// Computes the effective `xtask/src/` production LOC ceiling
/// (`max(MIN_XTASK_PROD_LOC_FLOOR, (system_prod_loc * MAX_XTASK_PROD_LOC_PCT) / 100)`),
/// failing closed (`None`) when `system_prod_loc == 0`.
pub const fn effective_xtask_prod_loc_cap(system_prod_loc: usize) -> Option<usize> {
    floored_ratio_cap(
        system_prod_loc,
        MIN_XTASK_PROD_LOC_FLOOR,
        MAX_XTASK_PROD_LOC_PCT,
    )
}

/// Computes the effective workspace `*/tests/*.rs` total-line ceiling
/// (`max(MIN_INTEGRATION_TEST_LINES_FLOOR, (system_prod_loc * MAX_INTEGRATION_TEST_LINES_PCT) / 100)`),
/// failing closed (`None`) when `system_prod_loc == 0`.
pub const fn effective_integration_test_lines_cap(system_prod_loc: usize) -> Option<usize> {
    floored_ratio_cap(
        system_prod_loc,
        MIN_INTEGRATION_TEST_LINES_FLOOR,
        MAX_INTEGRATION_TEST_LINES_PCT,
    )
}

/// Computes `actual / denom` in integer basis points (`0.01%` units, `actual * 10_000 / denom`),
/// returning `None` when `denom == 0`.
pub const fn ratio_basis_points(actual: usize, denom: usize) -> Option<u64> {
    if denom == 0 {
        return None;
    }
    let Some(scaled) = (actual as u128).checked_mul(10_000) else {
        return None;
    };
    let bp = scaled / (denom as u128);
    if bp > u64::MAX as u128 {
        None
    } else {
        Some(bp as u64)
    }
}

/// Maximum characters per line permitted across Rust and `.lmnk` sources (`<= 120`).
pub const MAX_LINE_COLS: usize = 120;

/// Linux target checked by `cargo xtask --check-unix`.
pub const UNIX_CHECK_TARGET: &str = "x86_64-unknown-linux-gnu";

/// Canonical two-line SPDX header identifier for source and configuration files.
pub const CANONICAL_SPDX_TOKEN: &str = "SPDX-License-Identifier: MIT OR Apache-2.0";

/// Maximum immediate subdirectories permitted in non-exempt repository directories (`<= 4`).
pub const MAX_IMMEDIATE_SUBDIRS: usize = 4;

/// Frozen archive paths that must remain untouched (`0 B` diff).
pub const FROZEN_ARCHIVE_PATHS: &[&str] = &[
    "CITATION.cff",
    "docs/paper/",
    "archive/fixtures/",
    "archive/eval/benchmarks.md",
    "adapters/llm/src/pooling/startup_prior_probes.txt",
];

macro_rules! words {
    { $($w:literal),* $(,)? } => { &[$($w),*] };
}

/// Directory names skipped during repository-wide hygiene and copyleft scans.
pub const FIX_EXCLUDED_DIRS: &[&str] = words! {
    ".git", "target", "build", "_build", ".cargo", ".venv", ".scratch", "node_modules", "vendor",
    "third_party", "3rdparty", "__pycache__", ".cache", "models", ".agent", ".agents",
    ".antigravity", ".gemini", ".idx", ".vscode", ".idea",
};

/// Canonical LiminiKa binary container and sealed-frame extensions (all non-`.lmnk` binary
/// formats) enforced as a single source of truth across `.gitignore`, `.gitattributes` (`binary`),
/// [`BINARY_OR_NON_LF_EXTS`], and [`FORBIDDEN_REPO_EXTENSIONS`].
pub const LIMINIKA_BINARY_CONTAINER_EXTS: &[&str] =
    &["lmnkb", "lmnkc", "lmnkl", "lmnkp", "lmsr", "lmsn"];

/// Binary or platform-CRLF extensions skipped during LF and text scans.
pub const BINARY_OR_NON_LF_EXTS: &[&str] = words! {
    "lmnkb", "lmnkc", "lmnkl", "lmnkp", "lmsr", "lmsn", "safetensors", "gguf", "bin", "spv",
    "png", "jpg", "jpeg", "gif", "ico", "pdf", "zip", "tar", "gz", "wasm", "a", "lib", "so",
    "dll", "dylib", "exe", "o", "obj", "pdb", "bat", "cmd",
};

/// File extensions requiring `// name: <rel>` + `// SPDX-License-Identifier:` headers.
pub const SLASH_HEADER_EXTS: &[&str] = &[
    "rs", "c", "cpp", "cc", "cxx", "h", "hpp", "inl", "cu", "cuh", "metal", "mm", "comp", "vert",
    "frag", "glsl", "hlsl", "wgsl", "slang", "hip", "cl", "lmnk",
];

/// File extensions requiring `# name: <rel>` + `# SPDX-License-Identifier:` headers.
pub const HASH_HEADER_EXTS: &[&str] = &["py", "sh", "cmake", "yml", "yaml"];

/// Exact file names requiring `# name: <rel>` + `# SPDX-License-Identifier:` headers.
pub const HASH_HEADER_NAMES: &[&str] = &[
    "Cargo.toml",
    "config.toml",
    "deny.toml",
    "CMakeLists.txt",
    ".clang-format",
    ".editorconfig",
    ".gitignore",
    ".gitattributes",
];

/// C/C++ file extensions formatted by `clang-format`.
pub const CPP_FORMAT_EXTS: &[&str] = &["h", "hpp", "inl", "c", "cpp", "cc", "cxx"];

/// Files permitted to define or call `Clearance::mint_verified` in production code (`Lv.0` axiom
/// definition and `Lv.1` junction resolution gate only).
pub const ALLOWED_CLEARANCE_GRANT_FILES: &[&str] = &[
    "substrate/abstraction/liminal/src/axiom.rs",
    "substrate/abstraction/kernel/src/junction.rs",
];

/// Pure mathematical lookup-table files allowed to construct numeric tables while strictly
/// forbidding any `fn` definitions, floats, or `unsafe` blocks.
pub const ALLOWED_PURE_LUT_FILES: &[&str] = &["substrate/abstraction/core/src/crc32_lut.rs"];

/// Single-source-of-truth constitutional banned vocabulary enforced uniformly by `purity.rs`,
/// `integrity_audit.rs`, and Permanent Tombstone `P-04` (`xtask/src/envelope/excisions.rs`).
pub const CONSTITUTIONAL_BANNED_VOCAB: &[&str] = words! {
    "gold", "moe", "hallucination", "hallucinations", "paranoia", "pheromone", "pheromones",
    "atlas", "seam", "oracle", "calm", "airlock", "bulkhead", "swarm", "hourglass", "waist",
    "gear", "fossil", "terrain", "airbag", "breathing", "flightrecorder", "flight_recorder",
    "bulwark", "sediment", "twin_world", "chaos", "dossier",
};

/// Globally prohibited compound tokens across all non-tooling workspace crates.
pub const GLOBAL_BANNED_COMPOUNDS: &[&str] = &["meta-os", "meta_os", "self_ref"];

/// External-domain compound tokens banned across domain-agnostic `substrate/*`.
pub const DOMAIN_BANNED_COMPOUNDS: &[&str] = &["kv_cache", "head_dim", "rest_api", "async_std"];

/// (a) LLM / ML / AI inference vocabulary banned across domain-agnostic `substrate/*`.
pub const DOMAIN_LLM_BANNED_WORDS: &[&str] = words! {
    "token", "tokens", "tokenizer", "tokenizers", "prompt", "prompts", "logit", "logits", "rope",
    "rotary", "persona", "personas", "vocab", "gguf", "ggml", "safetensors", "candle", "llm",
    "llms", "attention", "transformer", "transformers", "embedding", "embeddings", "cka", "rank1",
    "lora", "finetune", "finetuning", "perplexity", "chatml", "cuda", "cublas", "vram", "tensor",
    "tensors", "onnx", "pytorch", "huggingface", "softmax", "bpe", "chatbot", "copilot", "ollama",
    "vllm", "llamacpp", "openai", "anthropic", "mcp",
};

/// (b) Network / Web / RPC / P2P vocabulary banned across domain-agnostic `substrate/*`.
pub const DOMAIN_NET_BANNED_WORDS: &[&str] = words! {
    "http", "https", "websocket", "websockets", "grpc", "graphql", "tcp", "udp", "tls", "ssl",
    "dns", "oauth", "jwt", "libp2p", "socket", "sockets", "webhook", "webhooks", "mqtt", "smtp",
    "imap",
};

/// (c) Database / external storage engine vocabulary banned across domain-agnostic `substrate/*`.
pub const DOMAIN_DB_BANNED_WORDS: &[&str] = words! {
    "sql", "sqlite", "postgres", "postgresql", "mysql", "mariadb", "redis", "mongodb", "rocksdb",
    "lmdb", "duckdb", "nosql", "parquet", "cassandra", "dynamodb", "clickhouse", "leveldb",
    "vectordb", "qdrant", "milvus", "pinecone", "chromadb",
};

/// (d) GUI / desktop / game / media vocabulary banned across domain-agnostic `substrate/*`.
pub const DOMAIN_GUI_MEDIA_BANNED_WORDS: &[&str] = words! {
    "tauri", "electron", "webview", "html5", "xhtml", "innerhtml", "stylesheet", "css", "reactjs",
    "webgl", "wgpu", "vulkan", "directx", "opengl", "vrm", "gltf", "live2d", "sprite", "sprites",
    "shader", "shaders", "mascot", "avatar", "avatars", "steam", "steamworks", "unity3d",
    "unrealengine", "godot", "ffmpeg", "opencv", "audio", "microphone", "webcam", "pixel",
    "pixels", "framebuffer",
};

/// (e) Cloud / external async runtime stack vocabulary banned across domain-agnostic `substrate/*`.
pub const DOMAIN_CLOUD_ASYNC_BANNED_WORDS: &[&str] = words! {
    "docker", "kubernetes", "k8s", "aws", "gcp", "azure", "kafka", "rabbitmq", "tokio", "smol",
    "hyper", "axum", "actix", "tonic", "reqwest",
};

/// Categorized external-domain banlists enforced on `VocabPolicy::CoreDomainAgnostic` crates.
pub const CORE_DOMAIN_CATEGORIES: &[(&str, &[&str])] = &[
    ("LLM/ML", DOMAIN_LLM_BANNED_WORDS),
    ("net/web", DOMAIN_NET_BANNED_WORDS),
    ("db/storage", DOMAIN_DB_BANNED_WORDS),
    ("gui/media", DOMAIN_GUI_MEDIA_BANNED_WORDS),
    ("cloud/async", DOMAIN_CLOUD_ASYNC_BANNED_WORDS),
];

/// Relative path to the GitHub Actions CI workflow audited by external-tool contracts.
pub const CI_WORKFLOW_REL_PATH: &str = ".github/workflows/ci.yml";

/// Directory name prefixes skipped alongside [`FIX_EXCLUDED_DIRS`] during repository walks.
pub const EXCLUDED_DIR_PREFIXES: &[&str] = &["build-", "cmake-build"];

/// Registered static gate identifiers referenceable by `VerificationAnchor::XtaskGate`.
pub const REGISTERED_XTASK_GATE_IDS: &[&str] = words! {
    "dag", "passport", "boundary_roles", "default_deny_capabilities", "relative_topology",
    "sub_manifests", "copyleft", "purity", "unsafe_boundary", "clearance_confinement",
    "adapter_feature_isolation", "verification_envelope", "frozen_archive_integrity",
    "citation_cff_schema", "integrity_and_docs", "tree_audit", "workflow_audit",
    "c_header_parity", "boundary_coverage", "wire_audit", "excisions", "declassify_constitution",
    "no_raw_string_security_error", "envelope_axioms", "allowlist_audit",
    "design_rationale_freshness", "polyglot_terminal",
};

/// Non-Rust executable/source extensions confined strictly to `ffi/` (Rust-First boundary).
pub const POLYGLOT_CODE_EXTS: &[&str] = words! {
    "py", "pyw", "sh", "bash", "zsh", "ps1", "psm1", "bat", "cmd", "js", "mjs", "cjs", "ts",
    "mts", "cts", "rb", "pl", "php", "lua", "c", "cc", "cpp", "cxx", "h", "hpp", "hh", "inl",
    "java", "kt", "kts", "go", "swift", "cs", "fs", "zig", "nim", "dart", "r", "jl", "cu", "cuh",
    "metal", "mm",
};

/// Header extensions permitted inside `ffi/include/`.
pub const FFI_C_HEADER_EXTS: &[&str] = &["h", "hpp", "inl"];

/// C/C++ source/header extensions permitted inside `ffi/examples/` and `ffi/tests/`.
pub const FFI_C_CPP_CODE_EXTS: &[&str] = &["c", "cc", "cpp", "cxx", "h", "hpp", "hh", "inl"];

/// Canonical colorless 4-axis `4^d` lazy-folding axes for `ffi/bindings/` (>= 5 languages).
pub const POLYGLOT_FOLD_AXES: &[&str] = &["native", "vm", "script", "wasm"];

/// Maximum Bucket 1 production code files permitted per `ffi/bindings/` leaf unit (Width-4).
pub const MAX_POLYGLOT_PROD_FILES_PER_UNIT: usize = 4;

/// Maximum total lines permitted per single Bucket 1 or Bucket 3 file inside `ffi/bindings/`.
pub const MAX_POLYGLOT_FILE_LINES: usize = MAX_FILE_TOTAL_LINES;

/// Calibrated maximum total production lines per `ffi/bindings/` leaf unit (sized for a 1:1
/// 36-POD + 18-export ABI wrapper plus Prefix-Compat headroom while blocking fat harnesses).
pub const MAX_POLYGLOT_PROD_TOTAL_LINES_PER_UNIT: usize = 2_400;

/// Python standard-library modules banned in `ffi/bindings/` Bucket 1 production code so bindings
/// remain thin ABI wrappers without subprocesses, network I/O, or host locale coupling.
pub const POLYGLOT_PYTHON_FORBIDDEN_IMPORTS: &[&str] = words! {
    "subprocess", "socket", "http", "urllib", "multiprocessing", "locale", "shutil", "tempfile",
    "platform", "ftplib", "smtplib", "xmlrpc", "asyncio", "importlib",
};

/// Host physical probe commands and OS-dependent basename helpers forbidden in `ffi/bindings/`
/// Bucket 1 production code across all languages.
pub const POLYGLOT_FORBIDDEN_HOST_PROBE_TOKENS: &[&str] = &[
    "powercfg",
    "nvidia-smi",
    "/proc/meminfo",
    "sysctl",
    "os.path.basename",
    "ntpath.basename",
    "posixpath.basename",
];

/// Copyleft and non-permissive license tokens prohibited across non-Markdown repository files
/// (matched case-insensitively).
pub const COPYLEFT_FORBIDDEN_TOKENS: &[&str] = words! {
    "GPL-1.0", "GPL-2.0", "GPL-3.0", "GPLv2", "GPLv3", "LGPL-2.1", "LGPL-3.0", "AGPL-3.0",
    "SSPL-1.0", "CC-BY-NC", "CC-BY-SA", "MPL-1.1", "MPL-2.0", "EPL-1.0", "EPL-2.0", "CDDL-1.0",
    "EUPL-1.1", "EUPL-1.2", "PolyForm", "CPAL-1.0", "Watcom-1.0", "BUSL-1.1", "BSL-1.1",
};

/// Repository-relative paths excluded from the copyleft keyword scanner (policy/deny SSOTs only).
pub const COPYLEFT_SCAN_EXCLUDED_PATHS: &[&str] = &[
    "deny.toml",
    "archive/eval/candle_eval/deny.toml",
    ".github/workflows/ci.yml",
    "xtask/src/envelope/policy.rs",
];

/// Directory roots scanned for unauthorized `#[ignore]` / `#[cfg_attr(..., ignore)]` test attributes.
pub const IGNORE_SCAN_ROOTS: &[&str] = &[
    "substrate",
    "adapters",
    "platform",
    "apps",
    "tools/bench",
    "xtask",
    "archive/eval/candle_eval/src",
    "archive/eval/candle_eval/tests",
    "fuzz",
];

/// Single authorized `#[ignore]` entry in the workspace-wide allowlist.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IgnoredTestAllowEntry {
    /// Repository-relative POSIX file path.
    pub file: &'static str,
    /// Exact Rust test function name.
    pub fn_name: &'static str,
    /// Concise rationale for keeping this test manual-only.
    pub reason: &'static str,
}

/// Workspace-wide allowlist of explicitly authorized `#[ignore]` tests.
///
/// Any `#[ignore]` (including `#[cfg_attr(..., ignore)]`) outside this table fails closed in
/// `cargo xtask --check`, and stale entries whose test is removed or un-ignored also fail closed.
pub const GLOBAL_IGNORE_ALLOWLIST: &[IgnoredTestAllowEntry] = &[
    IgnoredTestAllowEntry {
        file: "substrate/abstraction/kernel/tests/zero_alloc.rs",
        fn_name: "release_single_path_latency_probe",
        reason: "Manual release-mode CPU nanosecond probe (not a CI pass/fail check).",
    },
    IgnoredTestAllowEntry {
        file: "substrate/abstraction/core/tests/zero_alloc_and_bench.rs",
        fn_name: "release_lv2_core_latency_probe",
        reason: "Manual release-mode CPU nanosecond probe (not a CI pass/fail check).",
    },
];

/// Declarative contract verifying that complementary specialized external tools remain wired in
/// `.github/workflows/ci.yml` alongside `xtask` (defense in depth).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExternalToolContract {
    /// Human-readable external tool or check name.
    pub name: &'static str,
    /// Owning CI job ID in `.github/workflows/ci.yml`.
    pub ci_job: &'static str,
    /// Required literal invocation tokens that must all appear inside that CI job block.
    pub required_tokens: &'static [&'static str],
    /// Role played outside `xtask`'s zero-dependency Rust scope.
    pub role: &'static str,
}

/// Complementary external tools monitored by `xtask` in `.github/workflows/ci.yml`.
pub const EXTERNAL_TOOL_CONTRACTS: &[ExternalToolContract] = &[
    ExternalToolContract {
        name: "cargo-deny (root workspace)",
        ci_job: "license-ip-gate",
        required_tokens: &["cargo deny --locked check advisories bans licenses sources"],
        role: "Advisory, license, ban, and registry audit for the unified root workspace.",
    },
    ExternalToolContract {
        name: "cargo-deny (decoupled eval workspace)",
        ci_job: "eval-supply-chain-gate",
        required_tokens: &["archive/eval/candle_eval/deny.toml"],
        role: "Isolated supply-chain audit for archive/eval/candle_eval decoupled from main PR gates.",
    },
    ExternalToolContract {
        name: "xtask copyleft scan",
        ci_job: "license-ip-gate",
        required_tokens: &["cargo run --locked -p xtask -- --check-copyleft"],
        role: "Single-source-of-truth copyleft keyword prohibition in Layer 1.",
    },
    ExternalToolContract {
        name: "xtask envelope + self-tests",
        ci_job: "hygiene-and-arch-check",
        required_tokens: &[
            "cargo run --locked -p xtask -- --fix --check",
            "cargo run --locked -p xtask -- --check",
            "cargo test --locked -p xtask",
        ],
        role: "Static envelope gates, map freshness, and positive-control mutation self-tests.",
    },
    ExternalToolContract {
        name: "CMake + CTest C11/C++20",
        ci_job: "cpp-build-matrix",
        required_tokens: &["cmake", "ctest", "LMNK_TEST_SHARED"],
        role: "Native C11/C++20 static and shared ABI compilation, sanitizers, and smoke tests.",
    },
    ExternalToolContract {
        name: "macOS unified Rust & C/C++ FFI check",
        ci_job: "macos-unified-check",
        required_tokens: &["cmake", "ctest", "cargo nextest run", "liminika-bench"],
        role: "Single serialized macOS job with 2-way step isolation (native Rust + bench, C/C++ FFI).",
    },
    ExternalToolContract {
        name: "Miri Strict Provenance",
        ci_job: "miri",
        required_tokens: &["-Zmiri-strict-provenance", "liminika-ffi"],
        role: "Undefined-behavior and strict-provenance verification for Lv.0..Lv.2 and FFI.",
    },
    ExternalToolContract {
        name: "Rustdoc + WASM + Fuzz compile",
        ci_job: "rust-check-matrix",
        required_tokens: &["wasm32-unknown-unknown", "cargo doc --locked", "fuzz"],
        role: "WASM portability across 11 crates, clean rustdoc, and fuzz compilation.",
    },
    ExternalToolContract {
        name: "lychee offline link check",
        ci_job: "docs-check",
        required_tokens: &["lychee-action", "--offline"],
        role: "Offline relative Markdown link verification across docs and security policy.",
    },
    ExternalToolContract {
        name: "Dynamic Shadow conformance (rust-check-matrix)",
        ci_job: "rust-check-matrix",
        required_tokens: &[
            "verify --conformance --target all",
            "verify_conformance_controls",
        ],
        role: "Seeded dynamic Shadow conformance and 4-pillar controls on Linux and Windows.",
    },
    ExternalToolContract {
        name: "Dynamic Shadow conformance (macos-unified-check)",
        ci_job: "macos-unified-check",
        required_tokens: &[
            "verify --conformance --target all",
            "verify_conformance_controls",
        ],
        role: "Seeded dynamic Shadow conformance and 4-pillar controls on macOS.",
    },
    ExternalToolContract {
        name: "Dynamic Shadow conformance (weekly-stable-rust-check)",
        ci_job: "weekly-stable-rust-check",
        required_tokens: &[
            "verify --conformance --target all",
            "verify_conformance_controls",
        ],
        role: "Weekly latest-stable regression watch for dynamic Shadow conformance.",
    },
];

macro_rules! pairs {
    { $( $a:literal => $b:literal ; )* } => { &[ $( ($a, $b) ),* ] };
}

/// Exact SHA-256 manifest of every file inside [`FROZEN_ARCHIVE_PATHS`] for offline `INV-03`
/// integrity enforcement without invoking `git`.
pub const FROZEN_ARCHIVE_SHA256_MANIFEST: &[(&str, &str)] = pairs! {
    "CITATION.cff" => "dcb238af3184ae692641d9b9d1efa13385bd60802b01c3eaad32d439d0f167e5";
    "docs/paper/README.md" => "02e12eb78bd3c40c100317e172ecc8cba4b752eb1b15ce96353e8bcb096e87dd";
    "docs/paper/en/GCSO.md" => "aaf59e855040e7bf48898193cf1e844263ff59d385b35e237f0ad480f294f714";
    "docs/paper/ja/GCSO.md" => "a2b4c0c13aea14608ea85aa6da5d912ab2eb4b92d447bfa9087964952a327817";
    "archive/eval/benchmarks.md" => "3be58eccabbdf326774cc761f88bccb38194a22a5541fbb4fd0b7f66b05462f5";
    "archive/fixtures/extended_boundary_probes.txt"
        => "43df612749871aab9058e216b603918e3da779dd76a2356b60cd6891f41c3351";
    "archive/fixtures/gcso_eval_samples.txt" => "73380cc5fe10c398c7df7e64d3cb8a6c39f5f407110aa620d294f3942d594782";
    "archive/fixtures/ja_multilingual_probes.txt" => "64d2099ea381cb0db22b846a23396c3b98ff73db4f761c3794fd988c87dc9644";
    "archive/fixtures/ood_selectivity_probes.txt" => "10f44575d95d420bec5cce5884d5314408fe11d57a14894779e0363a9a579d32";
    "archive/fixtures/steering_physics_probes.txt"
        => "3b31c0eac036a4eb9861dc383d596796caea9fe30eee96de4d4d73336ceb20db";
    "adapters/llm/src/pooling/startup_prior_probes.txt"
        => "057fc4ccfefeb7dc35d68d6b2af304df19548dfd6082375ee467ef37be1d0f36";
};

/// Audited source files inside `substrate/interpretation/ffi/src/` permitted to contain `unsafe`
/// blocks or item-scoped `#[allow(unsafe_code)]`.
pub const ALLOWED_FFI_UNSAFE_FILES: &[&str] = &[
    "substrate/interpretation/ffi/src/ffi_ptr.rs",
    "substrate/interpretation/ffi/src/lib.rs",
    "substrate/interpretation/ffi/src/kernel.rs",
    "substrate/interpretation/ffi/src/lacuna_table.rs",
    "substrate/interpretation/ffi/src/shadow.rs",
    "substrate/interpretation/ffi/src/state_banks.rs",
    "substrate/interpretation/ffi/src/container.rs",
];

/// Strict upper ceiling on audited `unsafe { ... }` blocks across `substrate/interpretation/ffi/src/`.
pub const MAX_FFI_UNSAFE_BLOCKS: usize = 18;

/// Minimum non-whitespace character count required after `SAFETY:` in `// SAFETY:` comments.
pub const MIN_SAFETY_COMMENT_BODY_CHARS: usize = 12;

/// Primitives strictly forbidden inside `substrate/interpretation/ffi/src/` production code.
pub const FFI_FORBIDDEN_PRIMITIVES: &[&str] = &[
    "c_void",
    "transmute",
    "transmute_copy",
    "assume_init",
    "cast_mut",
];

/// Integration test files authorized to use `unsafe` strictly for `GlobalAlloc` zero-alloc
/// instrumentation or calling `extern "C"` C-ABI exports.
pub const ALLOWED_TEST_UNSAFE_FILES: &[&str] = &[
    "substrate/abstraction/kernel/tests/zero_alloc.rs",
    "substrate/abstraction/core/tests/zero_alloc_and_bench.rs",
    "substrate/interpretation/ffi/tests/ffi_abi_diff.rs",
    "substrate/interpretation/ffi/tests/ffi_error_matrix.rs",
    "substrate/interpretation/ffi/tests/ffi_parity_and_adversarial.rs",
    "substrate/interpretation/ffi/tests/zero_alloc.rs",
    "substrate/interpretation/runtime/tests/zero_alloc.rs",
];

/// Fuzz targets explicitly authorized to invoke `extern "C"` C-ABI exports via audited `unsafe`
/// blocks (subject to mandatory substantive `// SAFETY:` comments and zero forbidden primitives).
pub const ALLOWED_FUZZ_UNSAFE_FILES: &[&str] = &["fuzz/fuzz_targets/ffi_abi_diff.rs"];

/// Isolated non-workspace Rust source directories subject to LF, two-line SPDX, `<= 120` cols,
/// `< 2,000` prod LOC, zero raw CJK, zero `unsafe`, and zero `#[allow(...)]` checks.
pub const ISOLATED_HYGIENE_DIRS: &[&str] = &[
    "archive/eval/candle_eval/src",
    "archive/eval/candle_eval/tests",
    "fuzz/fuzz_targets",
];

/// Isolated crate/binary root files required to carry unconditional `#![forbid(unsafe_code)]`.
pub const ISOLATED_FORBID_UNSAFE_ENTRIES: &[&str] = &[
    "archive/eval/candle_eval/src/lib.rs",
    "archive/eval/candle_eval/src/bin/contour_transfer.rs",
    "archive/eval/candle_eval/src/bin/full_stack_e2e.rs",
    "archive/eval/candle_eval/src/bin/gpu_smoke.rs",
    "archive/eval/candle_eval/src/bin/long_context_eval.rs",
    "archive/eval/candle_eval/src/bin/ministral_bench.rs",
    "archive/eval/candle_eval/src/bin/phi4_bench.rs",
];

/// Non-frozen `.txt` fixture files under `archive/eval/` required to carry `# name:` + `# SPDX` headers.
pub const HASH_HEADER_EXTRA_REL_PATHS: &[&str] =
    &["archive/eval/candle_eval/fixtures/gcso_long_context_ruler.txt"];

/// Non-deterministic stdlib API identifiers forbidden in production code of all pure `Rank 0` and
/// `Rank 1` `System` modules (`HashMap`/`HashSet` forbidden across all Rank 0/1 production files;
/// `SystemTime`/`Instant` forbidden outside explicitly allowlisted OS-clock thin shells).
pub const NONDETERMINISTIC_API_IDENTS: &[&str] = &["HashMap", "HashSet", "SystemTime", "Instant"];

/// Production panic macros forbidden in non-test source of all `substrate/*/*/src` and `adapters/*/src`.
pub const PROD_PANIC_MACROS: &[&str] = &["panic", "todo", "unimplemented"];

/// Production panic methods forbidden in non-test source of all `substrate/*/*/src` and `adapters/*/src`.
pub const PROD_PANIC_METHODS: &[&str] = &["unwrap", "unwrap_unchecked", "expect"];

/// Stdout/stderr debug macros forbidden in non-test production source of all library crates.
pub const LIB_STDOUT_MACROS: &[&str] = &["println", "eprintln", "print", "eprint", "dbg"];

/// Model identifiers and evaluation probe tokens forbidden in non-test executable code and string
/// literals inside `adapters/llm/src/` and `adapters/projection/src/` (anti-overfitting lock).
pub const ADAPTER_FORBIDDEN_MODEL_TOKENS: &[&str] = words! {
    "phi4", "phi-4", "ministral", "mistral", "llama", "gemma", "qwen", "deepseek", "canary-gcso",
    "beta_q7", "theta_max",
};

/// Public Markdown roots scanned for prohibited terminology and neutral technical prose tone
/// (frozen `docs/paper/` is excluded automatically).
pub const PUBLIC_DOC_ROOT_FILES: &[&str] = words! {
    "README.md", "README_ja.md", "AGENTS.md", "CONTRIBUTING.md", ".github/SECURITY.md",
};

/// Case-insensitive forbidden phrases/tokens in public Markdown prose (single-word constitutional
/// vocabulary is enforced via [`CONSTITUTIONAL_BANNED_VOCAB`]).
pub const PUBLIC_DOC_FORBIDDEN_TOKENS: &[&str] = words! {
    "monitorkernelaccess", "skill.md", "zero-knob", "atomic brick", "hard-reject wall",
    "border gate", "shader-cache", "safety rails", "confinement rails", "zero-aperture",
    "tare-subtracted", "pre-contact", "pure os", "host os",
};

/// Case-sensitive external companion app vocabulary prohibited in LiminiKa public docs & core.
pub const COMPANION_FORBIDDEN_EXACT_WORDS: &[&str] = &["Spine", "Ego", "Distortion"];

/// Stage A normalized compound sequences prohibited across public docs and non-tooling crates.
///
/// Defined strictly as split lowercase token slices (never concatenated) and matched after
/// CamelCase + non-alphanumeric decomposition so spacing, hyphenation, snake_case, and CamelCase
/// variants are all caught uniformly.
pub const NORMALIZED_FORBIDDEN_COMPOUNDS: &[&[&str]] = &[
    &["ever", "green"],
    &["presence", "anchor"],
    &["liminal", "conductor"],
    &["liminal", "fx"],
    &["studio", "guide"],
    &["part", "slot"],
    &["monitor", "access"],
    &["monitor", "kernel", "access"],
    &["kernel", "access"],
    &["your", "boundary"],
    &["your", "pace"],
    &["your", "desk"],
    &["e", "g", "o"],
    &["meta", "os"],
];

/// Stage B standalone short proper/external tokens prohibited after CamelCase + non-alphanumeric
/// decomposition (exact token match only — prevents substring collisions like `ego` in `category`
/// or `lami` in `liminal`). Constitutional single words live in [`CONSTITUTIONAL_BANNED_VOCAB`].
pub const NORMALIZED_FORBIDDEN_WORDS: &[&str] = words! {
    "spine", "ego", "distortion", "lamina", "lami", "steam", "workshop",
};

/// Dotted file-extension tokens prohibited across public docs and non-tooling crates, matched
/// case-insensitively with a leading `.` and non-alphanumeric trailing boundary (e.g., `.chr`).
pub const NORMALIZED_FORBIDDEN_DOT_EXTS: &[&str] = &["chr"];

/// Promotional/hype words prohibited in public Markdown prose (outside code blocks and backticks).
pub const PUBLIC_DOC_HYPE_WORDS: &[&str] = words! {
    "revolutionary", "blazingly", "game-changing", "magic", "magical", "unprecedented",
    "mind-blowing", "silver bullet",
};

/// Exact proper nouns allowed to carry `!` in public Markdown prose.
pub const PUBLIC_DOC_EXCLAMATION_ALLOWLIST: &[&str] = &["Doki Doki Literature Club!"];

/// Canonical toolchain and license metadata enforced across root, `archive/eval/candle_eval`, and `fuzz`.
pub const REQUIRED_WORKSPACE_EDITION: &str = "2024";
/// Canonical MSRV enforced across root, `archive/eval/candle_eval`, and `fuzz`.
pub const REQUIRED_WORKSPACE_MSRV: &str = "1.100.0";
/// Pinned nightly Rust toolchain used for Strict Provenance Miri verification (`ci.yml` + `--ci-local --full`).
pub const MIRI_NIGHTLY_TOOLCHAIN: &str = "nightly-2026-11-20";
/// Canonical SPDX license expression enforced across root, `archive/eval/candle_eval`, and `fuzz`.
pub const REQUIRED_WORKSPACE_LICENSE: &str = "MIT OR Apache-2.0";
/// Canonical Cargo resolver version enforced across root, `archive/eval/candle_eval`, and `fuzz`.
pub const REQUIRED_WORKSPACE_RESOLVER: &str = "3";
/// Isolated standalone manifests checked for toolchain and version parity with root `Cargo.toml`.
pub const ISOLATED_MANIFEST_PATHS: &[&str] =
    &["archive/eval/candle_eval/Cargo.toml", "fuzz/Cargo.toml"];

/// Cargo feature names strictly forbidden inside `[features].default` of any workspace or isolated
/// manifest (including `crate/feature` forwarding syntax).
pub const FORBIDDEN_DEFAULT_FEATURES: &[&str] = &["debug-inspector"];

/// Maximum permitted total byte size across all non-ignored repository files (`16 MiB`; baseline
/// is ~3.6 MiB — catches accidental `target/`, dataset, or model weight `.gitignore` leaks).
pub const MAX_REPO_TREE_TOTAL_BYTES: u64 = 16 * 1024 * 1024;

/// Maximum permitted byte size for any single non-ignored repository file (`512 KiB`; baseline max
/// is ~135 KiB — catches stray binaries, logs, or unignored model shards).
pub const MAX_REPO_SINGLE_FILE_BYTES: u64 = 512 * 1024;

/// Maximum permitted byte size for root `AGENTS.md` (`8 KiB` pointer-driven contributor guide).
pub const MAX_AGENTS_MD_BYTES: u64 = 8 * 1024;

/// Exact basenames permitted anywhere in the non-ignored repository tree regardless of extension.
pub const ALLOWED_REPO_EXACT_FILENAMES: &[&str] = words! {
    ".clang-format", ".editorconfig", ".gitattributes", ".gitignore", ".gitkeep", "CMakeLists.txt",
    "CITATION.cff", "Cargo.lock", "Cargo.toml", "LICENSE-APACHE", "LICENSE-CC-BY-4.0",
    "LICENSE-MIT", "deny.toml",
};

/// Lowercase file extensions explicitly permitted in the non-ignored repository tree.
pub const ALLOWED_REPO_EXTENSIONS: &[&str] = &[
    "c", "cff", "cmake", "cpp", "h", "hpp", "json", "lmnk", "lock", "md", "py", "rs", "sh", "toml",
    "txt", "yaml", "yml",
];

/// Lowercase dangerous, secret, temporary, container, or compiled artifact extensions strictly
/// forbidden inside the non-ignored repository tree (checked across both final and compound
/// segments such as `.lmnkl.corrupt`, `.tmp.1234`, or `.rs.bk`; includes legacy `.lmr2` solely as
/// a defensive block against accidental commits of retired binary files).
pub const FORBIDDEN_REPO_EXTENSIONS: &[&str] = words! {
    "a", "bak", "bearer", "bin", "bk", "ckpt", "corrupt", "crt", "dll", "dylib", "exe", "ggml",
    "gguf", "gz", "jsonl", "key", "lcov", "lib", "lmnkb", "lmnkc", "lmnkl", "lmnkp", "lmr2",
    "lmsn", "lmsr", "log",
    "ndjson", "o", "obj", "onnx", "p12", "pdb", "pem", "pfx", "profdata", "profraw", "pt", "pth",
    "pub", "safetensors", "sec", "secret", "secrets", "so", "swo", "swp", "tar", "tmp", "token",
    "zip",
};

/// Exact set of permitted top-level entries (files and directories) in the non-ignored repository
/// tree; checked bidirectionally so stray root artifacts and stale allowlist entries fail closed.
pub const ALLOWED_REPO_ROOT_ENTRIES: &[&str] = words! {
    ".cargo", ".clang-format", ".editorconfig", ".gitattributes", ".github", ".gitignore",
    "AGENTS.md", "CITATION.cff", "CONTRIBUTING.md", "Cargo.lock", "Cargo.toml", "LICENSE-APACHE",
    "LICENSE-CC-BY-4.0", "LICENSE-MIT", "LICENSE.md", "README.md", "README_ja.md", "adapters",
    "apps", "archive", "deny.toml", "docs", "examples", "ffi", "fuzz", "platform", "substrate",
    "tools", "xtask",
};

/// Exact set of `Cargo.lock` files permitted in the non-ignored repository tree (prevents
/// accidental creation of `fuzz/Cargo.lock` or stray lockfiles).
pub const ALLOWED_REPO_LOCKFILES: &[&str] = &["Cargo.lock", "archive/eval/candle_eval/Cargo.lock"];

/// Audited `(file_rel, method_name)` definitions permitted to declassify confined text or wire
/// buffers in production code (adding any new declassification method outside this table fails
/// closed).
pub const ALLOWED_DECLASSIFY_DEFINITIONS: &[(&str, &str)] = &[
    ("adapters/llm/src/confinement.rs", "expose_confined_str"),
    ("adapters/llm/src/confinement.rs", "expose_for_local_scope"),
    ("adapters/llm/src/wire.rs", "as_wire_bytes"),
];

/// Audited production `src/` files permitted to invoke declassification methods listed in
/// [`ALLOWED_DECLASSIFY_DEFINITIONS`].
pub const ALLOWED_DECLASSIFY_CALL_FILES: &[&str] = &[
    "adapters/llm/src/confinement.rs",
    "adapters/llm/src/packer.rs",
    "adapters/llm/src/wire.rs",
    "apps/liminika/llama/src/client.rs",
];

/// Strict upper ceiling on production declassification call sites across the entire repository.
pub const MAX_DECLASSIFY_CALLS: usize = 5;

/// Minimum non-whitespace character count required after `CONFINEMENT:` in `// CONFINEMENT:`
/// rationale comments guarding every production declassification call site.
pub const MIN_CONFINEMENT_COMMENT_BODY_CHARS: usize = 12;

/// Trait names prohibited inside `#[derive(...)]` on any `Confined*` type or entry in
/// [`crate::envelope::CONFINED_SECRET_TYPE_SPECS`] (prevents raw debug dumping, serialization,
/// short-circuit equality timing side-channels, and accidental hash-key leakage).
pub const CONFINED_FORBIDDEN_DERIVES: &[&str] =
    &["Debug", "Display", "Serialize", "PartialEq", "Eq", "Hash"];

/// Public boundary error enum monitored for test-only variant firing coverage and optional
/// raw-string payload prohibition.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MonitoredErrorEnum {
    /// Repository-relative POSIX source file declaring `pub enum <enum_name>`.
    pub file: &'static str,
    /// Exact Rust enum identifier.
    pub enum_name: &'static str,
    /// When `true`, `NoRawStringInSecurityError` forbids `String` / `PathBuf` / `OsString` / `Vec`
    /// fields anywhere in this enum's variant definitions.
    pub forbid_raw_string: bool,
}

macro_rules! err_enums {
    { $( $mode:ident ( $file:literal , $name:literal ) ; )* } => {
        &[ $( MonitoredErrorEnum {
            file: $file,
            enum_name: $name,
            forbid_raw_string: err_enums!(@strict $mode),
        } ),* ]
    };
    (@strict strict) => { true };
    (@strict allow_str) => { false };
}

/// Monitored public boundary error enums whose variants are dynamically extracted and verified
/// against test-only code across the workspace.
pub const MONITORED_ERROR_ENUMS: &[MonitoredErrorEnum] = err_enums! {
    strict("substrate/abstraction/liminal/src/frame.rs", "LacunaTableError");
    strict("substrate/abstraction/liminal/src/shadow.rs", "ShadowError");
    strict("substrate/abstraction/kernel/src/topology.rs", "TopologyError");
    strict("substrate/abstraction/core/src/container.rs", "ContainerError");
    strict("substrate/abstraction/core/src/crypto_port.rs", "CoreCryptoError");
    allow_str("substrate/interpretation/spec/src/parser.rs", "SpecErrorKind");
    allow_str("substrate/interpretation/spec/src/validate.rs", "SpecDiagnosticKind");
    strict("substrate/interpretation/codec/src/base_artifact.rs", "BaseArtifactError");
    strict("substrate/interpretation/codec/src/path_policy.rs", "PathGuardError");
    strict("substrate/interpretation/codec/src/state_store.rs", "StateStoreError");
    strict("substrate/interpretation/codec/src/state_store.rs", "StateVerificationFailure");
    strict("substrate/interpretation/codec/src/blueprint.rs", "GraphError");
    strict("substrate/interpretation/codec/src/ports.rs", "StorageError");
    strict("substrate/interpretation/codec/src/ports.rs", "CryptoError");
    strict("substrate/interpretation/codec/src/ports.rs", "AclEnforceError");
    strict("substrate/interpretation/codec/src/ports.rs", "ProcessError");
    strict("substrate/interpretation/codec/src/ports.rs", "NetError");
    strict("substrate/interpretation/codec/src/framing.rs", "FramingReject");
    strict("substrate/interpretation/codec/src/key_wrap.rs", "DekWrapError");
    strict("substrate/interpretation/codec/src/integrity_codec.rs", "IntegrityError");
    strict("substrate/interpretation/codec/src/package.rs", "LmnkPackageError");
    allow_str("substrate/interpretation/codec/src/spec_compiler.rs", "SpecCompileError");
    strict("substrate/interpretation/codec/src/spec_compiler.rs", "SpecCompileFailure");
    strict("substrate/interpretation/codec/src/state_io.rs", "StateIoError");
    strict("substrate/interpretation/codec/src/state_io.rs", "StateSectionFailure");
    strict("substrate/interpretation/codec/src/seal/mod.rs", "SlotSealError");
    strict("substrate/interpretation/codec/src/retained_seal.rs", "RetainedStoreError");
    strict("substrate/interpretation/codec/src/trace_codec.rs", "TraceCodecError");
    strict("substrate/interpretation/runtime/src/pager.rs", "PagerError");
    strict("substrate/interpretation/runtime/src/pager.rs", "SlotHookErrorKind");
    strict("substrate/interpretation/runtime/src/runtime.rs", "RuntimeError");
    strict("substrate/interpretation/runtime/src/frame_boundary.rs", "FrameBoundaryError");
    strict("substrate/interpretation/runtime/src/overlay.rs", "OverlayError");
    strict("substrate/interpretation/runtime/src/confinement/broadcast.rs", "BroadcastError");
    strict("substrate/interpretation/runtime/src/window_frame.rs", "WindowFocusError");
    strict("substrate/interpretation/runtime/src/verify/mod.rs", "VerifyError");
    strict("adapters/llm/src/calibration.rs", "CalibrationError");
    strict("adapters/llm/src/runtime_adapter/mod.rs", "LlmRuntimeError");
    strict("adapters/llm/src/wire_error.rs", "HttpError");
    strict("adapters/llm/src/wire_error.rs", "JsonError");
    strict("adapters/llm/src/wire_error.rs", "WireProtocolError");
    strict("adapters/shadow/src/error.rs", "ShadowSearchError");
    strict("adapters/shadow/src/runtime_bridge/mod.rs", "ShadowBridgeError");
    allow_str("apps/liminika/cli/src/commands.rs", "CliError");
    strict("apps/liminika/kit/src/environment.rs", "EnvironmentError");
    strict("apps/liminika/kit/src/error.rs", "KitError");
    strict("apps/liminika/kit/src/gateway/security.rs", "SecurityReject");
    strict("apps/liminika/kit/src/gateway/mod.rs", "GatewayError");
    strict("apps/liminika/llama/src/error.rs", "LlamaClientError");
};

/// Documented exclusion for a monitored Rust error enum variant that cannot be portably or
/// practically triggered in deterministic CI tests.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MonitoredErrorExclusion {
    /// Exact Rust enum identifier matching [`MONITORED_ERROR_ENUMS`].
    pub enum_name: &'static str,
    /// Exact variant identifier.
    pub variant_name: &'static str,
    /// Concise engineering rationale.
    pub reason: &'static str,
}

/// Strictly bounded exclusions for monitored public Rust error variants.
pub const MONITORED_ERROR_EXCLUSIONS: &[MonitoredErrorExclusion] = &[
    MonitoredErrorExclusion {
        enum_name: "GraphError",
        variant_name: "TopologyTemplateOverflow",
        reason: "Requires > 65,535 distinct validated SpaceTopology templates in one graph.",
    },
    MonitoredErrorExclusion {
        enum_name: "GraphError",
        variant_name: "UntrustedMutationClearance",
        reason: "Defense-in-depth Lv.3 guard; Lv.1 JunctionLink::mint_commit_with_report already \
                 forbids UNTRUSTED_IN and RESTRICT_EPHEMERAL before minting Commit clearance.",
    },
    MonitoredErrorExclusion {
        enum_name: "PagerError",
        variant_name: "InvalidBoundSpec",
        reason: "Defensive post-graph guard unreachable once GraphError::InvalidPolicy passes.",
    },
    MonitoredErrorExclusion {
        enum_name: "CoreCryptoError",
        variant_name: "UnsupportedScheme",
        reason: "PQ forward-compatibility guard unreachable while HashScheme, SigScheme, and \
                 AeadScheme are single-variant non_exhaustive enums.",
    },
    MonitoredErrorExclusion {
        enum_name: "StorageError",
        variant_name: "EphemeralPersistDenied",
        reason: "Reserved for external RawSlotStore implementations; built-in FsSlotStore has no \
                 ephemeral mode (enforced at SlotSealError/StateStoreError).",
    },
    MonitoredErrorExclusion {
        enum_name: "ProcessError",
        variant_name: "ExitFailed",
        reason: "Reserved for external ProcessLauncherPort implementations; built-in \
                 VerifiedChild::wait_code returns Ok(code) for non-zero exits.",
    },
    MonitoredErrorExclusion {
        enum_name: "ProcessError",
        variant_name: "Acl",
        reason: "Reserved From<AclEnforceError> port conversion; built-in platform/process \
                 surfaces ACL errors directly via AclEnforceError.",
    },
];

/// Documented exclusion for an intentionally reserved `LMNK_ERR_*` C-ABI status macro.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MonitoredCErrExclusion {
    /// Exact C macro name (`LMNK_ERR_*`).
    pub macro_name: &'static str,
    /// Concise engineering rationale.
    pub reason: &'static str,
}

/// Intentionally reserved C-ABI `0x0000_0B00` error macros not directly returned by any export
/// (empty: every live `LMNK_ERR_*` macro is returned and asserted in tests).
pub const MONITORED_C_ERR_EXCLUSIONS: &[MonitoredCErrExclusion] = &[];

/// External input format boundary requiring both deterministic corruption regression tests and a
/// live `fuzz/fuzz_targets/` harness.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExternalFormatCoverage {
    /// Canonical format extension label (e.g., `".lmnk"`).
    pub format_name: &'static str,
    /// Repository-relative POSIX path to the fuzz target file.
    pub fuzz_target_rel: &'static str,
    /// Deterministic corruption/fault-injection Rust test anchors `(file_rel, fn_name)`.
    pub corruption_tests: &'static [(&'static str, &'static str)],
}

/// All 5 external binary/text input formats enforced for dual corruption-test + fuzz coverage.
pub const EXTERNAL_FORMAT_COVERAGE: &[ExternalFormatCoverage] = &[
    ExternalFormatCoverage {
        format_name: ".lmnk",
        fuzz_target_rel: "fuzz/fuzz_targets/lmnk_spec.rs",
        corruption_tests: &[(
            "substrate/interpretation/codec/src/spec_compiler.rs",
            "lmnk_metamorphic_canonical_and_local_order_invariance",
        )],
    },
    ExternalFormatCoverage {
        format_name: ".lmnkp",
        fuzz_target_rel: "fuzz/fuzz_targets/lmnkp_package.rs",
        corruption_tests: &[(
            "substrate/interpretation/codec/src/package_tests.rs",
            "lmnkp_package_torn_write_bitrot_and_truncation_fail_closed",
        )],
    },
    ExternalFormatCoverage {
        format_name: ".lmnkc",
        fuzz_target_rel: "fuzz/fuzz_targets/lmnkc_container.rs",
        corruption_tests: &[(
            "substrate/abstraction/core/tests/container_fault_injection.rs",
            "lmnkc_container_torn_write_bitrot_and_zero_truncation_fail_closed",
        )],
    },
    ExternalFormatCoverage {
        format_name: ".lmnkl",
        fuzz_target_rel: "fuzz/fuzz_targets/lmnkl_state.rs",
        corruption_tests: &[(
            "substrate/interpretation/codec/tests/slot_seal_e2e.rs",
            "lmnkl_state_store_torn_write_bitrot_and_atomic_rollback_recovery",
        )],
    },
    ExternalFormatCoverage {
        format_name: "http+sse+json",
        fuzz_target_rel: "fuzz/fuzz_targets/llama_wire_parser.rs",
        corruption_tests: &[(
            "apps/liminika/llama/tests/fault_injection_and_confinement.rs",
            "ten_fault_injection_scenarios_and_hit_count_guards_fail_closed",
        )],
    },
];
