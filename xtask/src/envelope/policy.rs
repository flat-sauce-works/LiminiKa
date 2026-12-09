// name: xtask/src/envelope/policy.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Declarative repository hygiene ceilings, multi-domain vocabulary guardlists, copyleft
//! prohibition tokens, workspace-wide `#[ignore]` allowlist, and complementary external-tool
//! CI contracts.

/// Maximum production lines of code permitted per source file (`< 2,000`).
pub const MAX_PROD_LOC_PER_FILE: usize = 2000;

/// Maximum characters per line permitted across Rust and `.lmnk` sources (`<= 120`).
pub const MAX_LINE_COLS: usize = 120;

/// Linux target checked by `cargo xtask --check-unix`.
pub const UNIX_CHECK_TARGET: &str = "x86_64-unknown-linux-gnu";

/// Canonical two-line SPDX header identifier for source and configuration files.
pub const CANONICAL_SPDX_TOKEN: &str = "SPDX-License-Identifier: MIT OR Apache-2.0";

/// Frozen archive paths that must remain untouched (`0 B` diff).
pub const FROZEN_ARCHIVE_PATHS: &[&str] = &["CITATION.cff", "docs/paper/", "tests/fixtures/"];

/// Directory names skipped during repository-wide hygiene and copyleft scans.
pub const FIX_EXCLUDED_DIRS: &[&str] = &[
    ".git",
    "target",
    "build",
    "_build",
    ".cargo",
    ".venv",
    ".scratch",
    "node_modules",
    "vendor",
    "third_party",
    "3rdparty",
    "__pycache__",
    ".cache",
    "models",
    ".agent",
    ".agents",
    ".antigravity",
    ".gemini",
    ".idx",
    ".vscode",
    ".idea",
];

/// Binary or platform-CRLF extensions skipped during LF and text scans.
pub const BINARY_OR_NON_LF_EXTS: &[&str] = &[
    "lmnkc",
    "lmnkl",
    "lmnkp",
    "safetensors",
    "gguf",
    "bin",
    "spv",
    "png",
    "jpg",
    "jpeg",
    "gif",
    "ico",
    "pdf",
    "zip",
    "tar",
    "gz",
    "wasm",
    "a",
    "lib",
    "so",
    "dll",
    "dylib",
    "exe",
    "o",
    "obj",
    "pdb",
    "bat",
    "cmd",
];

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
    "CMakeLists.txt",
    ".clang-format",
    ".editorconfig",
    ".gitignore",
    ".gitattributes",
];

/// C/C++ file extensions formatted by `clang-format`.
pub const CPP_FORMAT_EXTS: &[&str] = &["h", "hpp", "inl", "c", "cpp", "cc", "cxx"];

/// Files permitted to define or call `Clearance::mint_verified` in production code (`Lv.0` axiom
/// definition and `Lv.1` seam resolution gate only).
pub const ALLOWED_CLEARANCE_GRANT_FILES: &[&str] =
    &["crates/liminal/src/axiom.rs", "crates/kernel/src/seam.rs"];

/// Pure mathematical lookup-table files allowed to construct numeric tables while strictly
/// forbidding any `fn` definitions, floats, or `unsafe` blocks.
pub const ALLOWED_PURE_LUT_FILES: &[&str] = &["crates/core/src/crc32_lut.rs"];

/// Globally prohibited vocabulary across all non-tooling workspace crates.
pub const GLOBAL_BANNED_WORDS: &[&str] = &[
    "gold",
    "moe",
    "hallucination",
    "hallucinations",
    "paranoia",
    "pheromone",
    "pheromones",
];

/// Globally prohibited compound tokens across all non-tooling workspace crates.
pub const GLOBAL_BANNED_COMPOUNDS: &[&str] = &["meta-os", "meta_os", "self_ref"];

/// External-domain compound tokens banned across domain-agnostic `crates/*`.
pub const DOMAIN_BANNED_COMPOUNDS: &[&str] = &["kv_cache", "head_dim", "rest_api", "async_std"];

/// (a) LLM / ML / AI inference vocabulary banned across domain-agnostic `crates/*`.
pub const DOMAIN_LLM_BANNED_WORDS: &[&str] = &[
    "token",
    "tokens",
    "tokenizer",
    "tokenizers",
    "prompt",
    "prompts",
    "logit",
    "logits",
    "rope",
    "rotary",
    "persona",
    "personas",
    "vocab",
    "gguf",
    "ggml",
    "safetensors",
    "candle",
    "llm",
    "llms",
    "attention",
    "transformer",
    "transformers",
    "embedding",
    "embeddings",
    "cka",
    "rank1",
    "lora",
    "finetune",
    "finetuning",
    "perplexity",
    "chatml",
    "cuda",
    "cublas",
    "vram",
    "tensor",
    "tensors",
    "onnx",
    "pytorch",
    "huggingface",
    "softmax",
    "bpe",
];

/// (b) Network / Web / RPC / P2P vocabulary banned across domain-agnostic `crates/*`.
pub const DOMAIN_NET_BANNED_WORDS: &[&str] = &[
    "http",
    "https",
    "websocket",
    "websockets",
    "grpc",
    "graphql",
    "tcp",
    "udp",
    "tls",
    "ssl",
    "dns",
    "oauth",
    "jwt",
    "libp2p",
    "socket",
    "sockets",
    "webhook",
    "webhooks",
    "mqtt",
    "smtp",
    "imap",
];

/// (c) Database / external storage engine vocabulary banned across domain-agnostic `crates/*`.
pub const DOMAIN_DB_BANNED_WORDS: &[&str] = &[
    "sql",
    "sqlite",
    "postgres",
    "postgresql",
    "mysql",
    "mariadb",
    "redis",
    "mongodb",
    "rocksdb",
    "lmdb",
    "duckdb",
    "nosql",
    "parquet",
    "cassandra",
    "dynamodb",
    "clickhouse",
    "leveldb",
];

/// (d) GUI / desktop / game / media vocabulary banned across domain-agnostic `crates/*`.
pub const DOMAIN_GUI_MEDIA_BANNED_WORDS: &[&str] = &[
    "tauri",
    "electron",
    "webview",
    "html5",
    "xhtml",
    "innerhtml",
    "stylesheet",
    "css",
    "reactjs",
    "webgl",
    "wgpu",
    "vulkan",
    "directx",
    "opengl",
    "vrm",
    "gltf",
    "live2d",
    "sprite",
    "sprites",
    "shader",
    "shaders",
    "mascot",
    "avatar",
    "avatars",
    "steam",
    "steamworks",
    "unity3d",
    "unrealengine",
    "godot",
    "ffmpeg",
    "opencv",
    "audio",
    "microphone",
    "webcam",
    "pixel",
    "pixels",
    "framebuffer",
];

/// (e) Cloud / external async runtime stack vocabulary banned across domain-agnostic `crates/*`.
pub const DOMAIN_CLOUD_ASYNC_BANNED_WORDS: &[&str] = &[
    "docker",
    "kubernetes",
    "k8s",
    "aws",
    "gcp",
    "azure",
    "kafka",
    "rabbitmq",
    "tokio",
    "smol",
    "hyper",
    "axum",
    "actix",
    "tonic",
    "reqwest",
];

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
pub const REGISTERED_XTASK_GATE_IDS: &[&str] = &[
    "dag",
    "copyleft",
    "purity",
    "unsafe_boundary",
    "clearance_confinement",
    "adapter_feature_isolation",
    "verification_envelope",
];

/// Copyleft and non-permissive license tokens prohibited across non-Markdown repository files
/// (matched case-insensitively).
pub const COPYLEFT_FORBIDDEN_TOKENS: &[&str] = &[
    "GPL-1.0",
    "GPL-2.0",
    "GPL-3.0",
    "GPLv2",
    "GPLv3",
    "LGPL-2.1",
    "LGPL-3.0",
    "AGPL-3.0",
    "SSPL-1.0",
    "CC-BY-NC",
    "CC-BY-SA",
    "MPL-1.1",
    "MPL-2.0",
    "EPL-1.0",
    "EPL-2.0",
    "CDDL-1.0",
    "EUPL-1.1",
    "EUPL-1.2",
    "PolyForm",
    "CPAL-1.0",
    "Watcom-1.0",
    "BUSL-1.1",
    "BSL-1.1",
];

/// Repository-relative paths excluded from the copyleft keyword scanner (policy/deny SSOTs only).
pub const COPYLEFT_SCAN_EXCLUDED_PATHS: &[&str] = &[
    "deny.toml",
    "eval/candle_eval/deny.toml",
    ".github/workflows/ci.yml",
    "xtask/src/envelope/policy.rs",
];

/// Directory roots scanned for unauthorized `#[ignore]` / `#[cfg_attr(..., ignore)]` test attributes.
pub const IGNORE_SCAN_ROOTS: &[&str] = &[
    "crates",
    "adapters",
    "xtask",
    "eval/candle_eval/src",
    "eval/candle_eval/tests",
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
        file: "crates/kernel/tests/zero_alloc.rs",
        fn_name: "release_single_path_latency_probe",
        reason: "Manual release-mode CPU nanosecond probe (not a CI pass/fail check).",
    },
    IgnoredTestAllowEntry {
        file: "crates/core/tests/zero_alloc_and_bench.rs",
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
        name: "cargo-deny (root + candle_eval)",
        ci_job: "license-ip-gate",
        required_tokens: &[
            "cargo deny --locked check advisories bans licenses sources",
            "eval/candle_eval/deny.toml",
        ],
        role: "Advisory, license, ban, and registry audit across both Cargo.lock files.",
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
        required_tokens: &["cmake", "ctest"],
        role: "Native C11/C++20 ABI compilation, sanitizers, and smoke tests across 3 OSes.",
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
        role: "WASM portability, clean rustdoc, feature matrix, and fuzz target compilation.",
    },
    ExternalToolContract {
        name: "lychee offline link check",
        ci_job: "docs-check",
        required_tokens: &["lychee-action", "--offline"],
        role: "Offline relative Markdown link verification across docs and security policy.",
    },
];
