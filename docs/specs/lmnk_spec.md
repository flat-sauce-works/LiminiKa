# LiminiKa Declarative `.lmnk 1.0` Specification

## 1. Scope & Purity Guarantees

`liminika-spec` (`substrate/interpretation/spec`) is a zero-dependency (`0` internal deps, `0` external deps), `#![forbid(unsafe_code)]`, zero-float, zero-`std::fs`, `wasm32-unknown-unknown`-compatible recursive-descent lexer, parser, structural validator, local-subtree detacher, and canonical renderer for `.lmnk 1.0` boundary blueprints (`parse_and_validate_lmnk`).

- **Structure-Only Design**: `.lmnk 1.0` files begin with a mandatory `lmnk 1.0` version header and declare strictly structural topology across **6 orthogonal axes** (`domain`, `zone`, `mode`, `bypass`, `temporal`, `cadence`), depth `>= 2` parent-turn decay (`parent_decay_epochs`), non-unfolding cross-boundary links (`observes`), roles, policy tags, confinement restrictions, and content-addressed BLAKE3 resources. Floating-point tuning weights and empirical thresholds are lexically rejected (`SpecErrorKind::LexError`).
- **Default-Deny Omission**: Low-level `port`, `lane`, and `sig_hint` declarations may be omitted. When omitted, `liminika-codec::spec_compiler` synthesizes a minimal Default-Deny topology (internal anchor at slot `0` with `egress_sink` stripped, synthesized lanes excluding every `egress_sink` port so external egress requires explicit opt-in, and deterministic `sig_hint` derived from space and port names).
- **Compilation Layer**: `substrate/interpretation/codec/src/spec_compiler.rs` (`compile_spec_to_blueprint`, `compile_lmnk_source_to_audited`) and `liminika-runtime::TopologyGraph` compile a validated `SpecDocument` into an audited graph (Kahn DAG ordering, Active-only-cites-Active domain check, indirect egress audit, `SpaceTopology` template interning, and 2-stage `detach_local()`-invariant `public_base_crc32`).

---

## 2. Lexical Rules & Hard DoS Caps

### 2.1 Header, Comments & Tokens

- **Mandatory version header**: Every document must begin (after optional whitespace and `//` comments) with `lmnk 1.0` (`major == 1 && minor == 0`). Missing or unsupported versions fail closed with `SpecErrorKind::UnsupportedVersion`.
- **Line comments**: Only `// ...` is accepted (`#` is rejected fail-closed with `SpecErrorKind::LexError`).
- **Punctuation**: `{`, `}`, `=`, `|`, `:`.
- **Identifiers**: Start with `[A-Za-z_]` followed by `[A-Za-z0-9_]*` (max `64` bytes).
- **Unsigned 32-bit integers**: Decimal (`0..=4294967295`) or hexadecimal (`0x...`). Negative numbers and floating-point literals (e.g., `0.85`, `1.5s`) are rejected.
- **Duration literals (`cadence`)**: Unsigned decimal integer immediately followed by a single unit suffix: `s` (seconds), `m` (`60` s), `h` (`3600` s), or `d` (`86400` s), checked against `u32` overflow (`checked_mul`). Bare numbers and unknown units fail closed.
- **Booleans**: `true` or `false`.
- **String literals**: Single-line double-quoted `"..."` strings. Embedded newlines, NUL (`0x00`), ASCII control bytes (`< 0x20`), and DEL (`0x7F`) are rejected.
- **Source Spans**: Every declaration and `SpecError` carries a 1-based `Span { line, col }`.

### 2.2 Hard Parser & Validator Limits (`substrate/interpretation/spec/src/parser.rs`)

| Constant | Limit | Purpose |
| :--- | ---: | :--- |
| `LMNK_SPEC_MAX_INPUT_BYTES` | `1,048,576` B (`1 MiB`) | Upper bound on UTF-8 source byte size |
| `LMNK_SPEC_MAX_LEXEMES` | `65,536` lexemes | Upper bound on lexed token stream |
| `LMNK_SPEC_MAX_IDENT_LEN` | `64` bytes | Upper bound on identifier length |
| `LMNK_SPEC_MAX_SPACES` | `4,096` spaces | Upper bound on spaces per document |
| `LMNK_SPEC_MAX_NEST_DEPTH` | `16` levels | Upper bound on recursive `space` nesting |
| `LMNK_SPEC_MAX_RESOURCES` | `256` resources | Upper bound on top-level `resource` blocks |
| `LMNK_SPEC_MAX_PORTS_PER_SPACE` | `16` ports | Matches `Lv.0 MAX_PORTS` |
| `LMNK_SPEC_MAX_LANES_PER_SPACE` | `8` lanes | Matches `Lv.1 MAX_LANES` |
| `LMNK_SPEC_MAX_PARENTS_PER_SPACE` | `4` parents | Matches `MAX_LAYER_PARENTS` (`Lanes4` / `Shadow` width) |

---

## 3. Grammar & Six Orthogonal Axes

A `.lmnk 1.0` document begins with `lmnk 1.0`, followed by zero or more top-level `resource` declarations and one or more `space` declarations (unknown properties or values always fail closed):

```ebnf
document      := "lmnk" "1.0" ( resource_decl | space_decl )+ ;

resource_decl := "resource" IDENT "{" resource_item* "}" ;
resource_item := "path" "=" STRING
               | "blake3" "=" STRING ;

space_decl    := "space" IDENT "{" space_item* "}" ;
parent_decl   := IDENT ( ":" ( IDENT | UINT ) )? ;
space_item    := "parents" "=" parent_decl ( "|" parent_decl )*
               | "required_parents" "=" IDENT ( "|" IDENT )*
               | "domain" "=" ( "state" | "contact" | "trace" | "verify" )
               | "zone" "=" ( "public" | "confined" )
               | "mode" "=" ( "strict" | "residual" )
               | "bypass" "=" BOOL
               | "temporal" "=" ( "temporal" | "timeless" )
               | "cadence" "=" DURATION
               | "parent_decay_epochs" "=" UINT
               | "role" "=" port_role ( "|" port_role )*
               | "tags" "=" policy_tag ( "|" policy_tag )*
               | "restrict" "=" restrict_flag ( "|" restrict_flag )*
               | "state" "=" STRING
               | "sig_hint" "=" UINT
               | "observes" "=" IDENT ( "|" IDENT )*
               | "uses" "=" IDENT ( "|" IDENT )*
               | port_decl
               | lane_decl
               | space_decl ;

port_decl     := "port" IDENT "{" port_item* "}" ;
port_item     := "slot" "=" UINT
               | "role" "=" port_role ( "|" port_role )*
               | "tags" "=" policy_tag ( "|" policy_tag )*
               | "restrict" "=" restrict_flag ( "|" restrict_flag )*
               | "observes" "=" IDENT ;

lane_decl     := "lane" IDENT "{" lane_item* "}" ;
lane_item     := "ports" "=" IDENT ( "|" IDENT )*
               | "required" "=" IDENT ( "|" IDENT )*
               | "bypass_ok" "=" BOOL
               | "egress_path" "=" BOOL ;
```

### 3.1 Six Orthogonal Axes & Keyword Reference

| Category | Keywords & Default | Corresponding `Lv.0` / `Lv.1` / `R1` Semantics |
| :--- | :--- | :--- |
| **Axis 1: `domain`** | `state` (root default; Active·Internal), `contact` (Active·External), `trace` (Passive·Observation), `verify` (Passive·Introspection); children inherit parent domain | `RootDomain::{State, Contact, Trace, Verify}` |
| **Axis 2: `zone`** | `public` (default), `confined` (expands strictly to `POLICY_TAG_LOCAL_ONLY` + `RESTRICT_LOCAL_ONLY \| RESTRICT_NO_EGRESS`; never auto-stamps `POLICY_TAG_SECRET`) | Two-zone confinement & `detach_local()` partition |
| **Axis 3: `mode`** | `strict` (default), `residual` | `KernelMode::{Strict, Residual}` |
| **Axis 4: `bypass`** | `true` (default), `false` (prohibits early nominal return) | `TOPOLOGY_FLAG_ALLOW_BYPASS` |
| **Axis 5: `temporal`** | `temporal` (default), `timeless` | `TemporalKind::{Temporal, Timeless}` / `TOPOLOGY_FLAG_TIMELESS` |
| **Axis 6: `cadence`** | `<u32><s\|m\|h\|d>` (depth `<= 1` only; canonical renderer normalizes to `<u32>s`; forbidden at depth `>= 2`, on `temporal = timeless`, or combined with `parent_decay_epochs` — including `0s` / `0`) | `DecayUnitSec` |
| **`role`** | `anchor`, `subspace`, `residual`, `temporal`, `timeless`, `topology_view` | `PORT_ROLE_*` (`0x3F`) |
| **`tags`** | `secret`, `untrusted_in`, `egress_sink`, `destructive`, `pinned_guard` | `POLICY_TAG_*` (`0x3F` known mask; `0x1F` explicit bits, `local_only` is controlled exclusively by `zone = confined`) |
| **`restrict`** | `no_egress`, `ephemeral`, `pinned` | `RESTRICT_*` (`0x0F` known mask; `0x0E` explicit bits, `local_only` is controlled exclusively by `zone = confined`) |
| **Resource digest** | `blake3` (64 hex chars, normalized to lowercase) | `0xFF01` / `integrity.lmnkhash` |

---

## 4. Semantic Validation & Two-Stage `detach_local()` Invariance

`validate_document` and `compile_spec_to_blueprint` enforce fail-closed structural invariants:

1. **Non-empty & unique identifiers**: At least one `space` must exist; space names, top-level `resource` names, and per-space `port` / `lane` names must be unique (`SpecErrorKind::DuplicateName`).
2. **Valid references & unified multi-parent DAG (`parents` / `required_parents`)**: Every `parents` entry (`1..=4`, syntax `parents = <parent>[:<port>] [| <parent>[:<port>]]*`, exact declaration order preserved for `Lanes4` and `required_parent_mask`, no duplicates or self-parent; legacy `parent` and `parent_port` keywords are removed and rejected fail-closed), `required_parents` (strict subset of declared direct parents, no duplicates), lane `ports`/`required` entry, and `uses` resource reference must resolve (`SpecErrorKind::UnknownReference` / `DuplicateName` / `LimitExceeded`). Explicit port `slot` indices must lie in `0..16` with no collisions.
3. **Content-addressed BLAKE3 digests & paths**: Every `resource` must specify a non-empty `path` (POSIX relative confinement is enforced downstream by `liminika-codec::path_policy` and `liminika-platform-fs`) and one valid 64-character ASCII hexadecimal `blake3` digest, normalized to lowercase (`SpecErrorKind::InvalidDigest`).
4. **No `public` child beneath any `confined` ancestor**: A `zone = public` child space placed under any `zone = confined` parent is unconditionally rejected (`SpecErrorKind::PortableUnderLocalParent`). Likewise, a `public` space cannot `observes` a `confined` target (`SpecErrorKind::InvalidStructure`).
5. **Two-axis depth-bounded absence clocks (`LayerDepth = max(parent_depths) + 1`) & `Timeless` freeze**: Physical wall-clock absence decay (`cadence`) is permitted strictly at `depth <= 1`; any `cadence` at `depth >= 2` (including `0s`) is rejected fail-closed. Spaces at `depth >= 2` use discrete parent step-turn decay (`parent_decay_epochs`). `temporal = timeless` spaces reject any `cadence` (including `0s`) and any `parent_decay_epochs` (including `0`), and `cadence` cannot be combined with `parent_decay_epochs` (including `0s` / `0`) on the same space.
6. **Non-unfolding `observes` links**: Space-level (`observes = a | b`) and port-level (`port p { observes = a }`) cross-boundary links must reference existing distinct spaces (self-observation and duplicate `observes` targets within a space are rejected fail-closed) without exceeding `16` ports per space.
7. **Four root domains, heterogeneous multi-parent domain lock & Active-only-cites-Active**: When a multi-parent space omits `domain`, all direct parents must resolve to the same root domain; heterogeneous multi-parent merges without explicit `domain = ...` fail closed with `SpecErrorKind::AmbiguousInheritedDomain`. Active spaces (`state` / `contact`) cannot have any Passive (`trace` / `verify`) parent or `observes` a Passive target, while Passive spaces may observe Active or Passive targets without perturbing them.
8. **Two-Stage `detach_local()` Invariance & Canonical Idempotence**:
   - Calling `SpecDocument::detach_local()` removes every `zone = confined` subtree, `.lmnkl` `state` binding, and unreferenced resource while preserving resolved root domains.
   - `spec_compiler.rs` allocates portable implicit parent-port and `observes` slots strictly before any `confined` slot (portable-first pass ordering). Consequently, regardless of whether `confined` children appear before, between, or after `public` children, (a) `public_base_crc32()` is bit-identical before and after `detach_local()`, and (b) every `public` child's resolved parent port slots and portable port definitions are invariant between local execution and detached portable packages.
   - `render_canonical()` emits deterministic `.lmnk 1.0` text (`cadence` normalized to `<u32>s`, comments stripped) that satisfies `parse(render(doc)) == doc` idempotently.

### 4.1 Four-Root-Domain Selection & Multi-Parent Upward `LOCAL_ONLY` Propagation

Use the four empirically frozen root domains as follows:
- **`state` vs. `contact` (Active)**: Choose `state` (default) for internal working state, decaying traces, or `timeless` reference anchors; choose `contact` for spaces that interface with external sidecars, egress sinks, or process boundaries gated by `Clearance<Action|Commit>`.
- **`trace` vs. `verify` (Passive)**: Choose `trace` for passive runtime observation (`ShadowTraceRecord` / Level-1 skeletons); choose `verify` for passive offline Replay, `FirstDivergenceCell` auditing, and bounded `ddmin --map` shrinking. Active spaces can never cite Passive spaces (`Active-only-cites-Active`).

When a `zone = confined` child attaches beneath one or more `zone = public` parents in a multi-parent DAG, `LOCAL_ONLY` / `NO_EGRESS` taint propagates strictly **upward** along parent edges while sibling `public` branches stay eligible for `PublicOnly` observation:

```text
  [parent_a (public)]   [parent_b (public)]   <-- both absorb upward LOCAL_ONLY taint
         |     \          /     |                 from confined_merge (cannot leak into
         v      \        /      v                 PublicOnly broadcast views)
  [pub_sib_a]    v      v   [pub_sib_b]       <-- remain PublicOnly-eligible (0-bit NI)
            [confined_merge]                  <-- zone = confined; detached cleanly by
         (parents = parent_a | parent_b)          `detach_local()` with invariant public_base_crc32
```

---

## 5. Canonical Examples & CLI Commands

Four canonical `.lmnk 1.0` specifications live in [`examples/spec/`](../../examples/spec/):

- [`examples/spec/composite_demo.lmnk`](../../examples/spec/composite_demo.lmnk): Multi-port, multi-lane hub with `fact_archive` (`pinned`), `egress_gateway` (`egress_sink`), and `history_local` (`zone = confined`, `.lmnkl` state).
- [`examples/spec/dialogue_space.lmnk`](../../examples/spec/dialogue_space.lmnk): Concise `.lmnk 1.0` dialogue blueprint using Default-Deny omitted `port`/`lane` synthesis across `active_dialogue`, `shared_reference`, and `confined_notes` (`zone = confined`).
- [`examples/spec/hierarchy_timescale.lmnk`](../../examples/spec/hierarchy_timescale.lmnk): Multi-timescale nested hierarchy combining depth `<= 1` `cadence` (`1d -> 1h`), depth `2` `parent_decay_epochs = 4`, a `temporal = timeless` baseline, and a non-unfolding `observes` cross-boundary link (100% portable).
- [`examples/spec/multi_parent_dag.lmnk`](../../examples/spec/multi_parent_dag.lmnk): Multi-parent one-way DAG demonstrating `parents = a | b`, `required_parents`, diamond convergence, explicit cross-domain merge, and two-zone `detach_local()` invariance.

### CLI Workflow (`liminika-cli`)

`*.lmnkp` and `*.key` outputs are `.gitignore`-protected so local artifacts stay out of version control. Every subcommand (`init`, `check`, `inspect`, `hash`, `keygen`, `pack`, `verify`, `serve`, `env`) supports deterministic exit codes (`0` success, `1` runtime/IO/parse/conformance error, `2` usage, `3` policy/confinement/integrity/simulation), and all subcommands (including `hash --json` and `env --json`) support host-path-free `--json` output:

```bash
# 0. Scaffold a starter public + confined .lmnk 1.0 blueprint (requires --force to overwrite)
cargo run --locked -p liminika-cli -- init my_domain.lmnk

# 1. Validate and statically audit a .lmnk specification through TopologyGraph (or dry-run --simulate)
cargo run --locked -p liminika-cli -- check examples/spec/composite_demo.lmnk
cargo run --locked -p liminika-cli -- check examples/spec/composite_demo.lmnk --detach-local
cargo run --locked -p liminika-cli -- verify examples/spec/composite_demo.lmnk --simulate --steps 16

# 2. Emit write-only Mermaid diagram or compute a bounded BLAKE3 digest for a resource file
cargo run --locked -p liminika-cli -- inspect examples/spec/composite_demo.lmnk --mermaid
cargo run --locked -p liminika-cli -- hash examples/spec/composite_demo.lmnk

# 3. Generate Ed25519 keys (--force required to overwrite), pack (BLAKE3), and verify
cargo run --locked -p liminika-cli -- keygen --secret dev.key --public dev.pub
cargo run --locked -p liminika-cli -- pack examples/spec/composite_demo.lmnk \
  --out composite_demo.lmnkp --detach-local --sign-key dev.key
cargo run --locked -p liminika-cli -- verify composite_demo.lmnkp --pubkey dev.pub --simulate

# 4. Pack a 100% portable blueprint with BLAKE3 integrity
cargo run --locked -p liminika-cli -- pack examples/spec/hierarchy_timescale.lmnk \
  --out hierarchy.lmnkp
cargo run --locked -p liminika-cli -- verify hierarchy.lmnkp

# 5. Serve the non-LLM Shadow gateway on loopback or run dynamic conformance checks
cargo run --locked -p liminika-cli -- serve --shadow --bind 127.0.0.1:0 --generate-bearer-file dev.token --max-requests 4 --json
cargo run --locked -p liminika-cli -- verify --conformance --target all --seeds 16 --steps 16 --json
```
