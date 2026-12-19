# LiminiKa Declarative `.lmnk` Specification

## 1. Scope & Purity Guarantees

`liminika-spec` (`substrate/interpretation/spec`) is a zero-dependency (`0` internal deps, `0` external deps), `#![forbid(unsafe_code)]`, zero-float, zero-`std::fs`, `wasm32-unknown-unknown`-compatible recursive-descent lexer, parser, structural validator, local-subtree detacher, and canonical renderer for `.lmnk` boundary blueprints (`parse_and_validate_lmnk`).

- **Structure-Only Design**: `.lmnk` files declare strictly structural topology, root domain classification (`domain = state | contact | trace | verify`), temporal ontology (`kind = temporal | timeless`), non-unfolding cross-boundary links (`observes`), roles, policy tags, confinement restrictions, content-addressed resources, and discrete absence-decay clocks (`decay_unit_sec` at `depth <= 1`, `parent_decay_epochs` at `depth >= 2`). Floating-point tuning weights and empirical thresholds are lexically rejected (`SpecErrorKind::LexError`).
- **Compilation Layer**: `substrate/interpretation/runtime/src/spec_compiler.rs` (`compile_spec_to_blueprint`, `compile_lmnk_source_to_graph`) compiles a validated `SpecDocument` into a `liminika-runtime::TopologyGraph` (Kahn DAG ordering, Active-only-cites-Active domain check, indirect egress audit, `SpaceTopology` template interning, and sibling-order-invariant `public_base_crc32`).

---

## 2. Lexical Rules & Hard DoS Caps

### 2.1 Comments & Tokens

- **Line comments**: Both `// ...` and `# ...` skip to the next `\n`.
- **Punctuation**: `{`, `}`, `=`, `|`.
- **Identifiers**: Start with `[A-Za-z_]` followed by `[A-Za-z0-9_]*` (max `64` bytes).
- **Unsigned 32-bit integers**: Decimal (`0..=4294967295`) or hexadecimal (`0x...`). Negative numbers and floating-point literals (e.g., `0.85`) are rejected.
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

---

## 3. Grammar & Keywords

A `.lmnk` document contains zero or more top-level `resource` declarations and one or more `space` declarations (documents with zero spaces are rejected):

```ebnf
document      := ( resource_decl | space_decl )+ ;

resource_decl := "resource" IDENT "{" resource_item* "}" ;
resource_item := "path" "=" STRING
               | "blake3" "=" STRING
               | "sha256" "=" STRING ;

space_decl    := "space" IDENT "{" space_item* "}" ;
space_item    := "parent" "=" IDENT
               | "parent_port" "=" ( IDENT | UINT )
               | "domain" "=" ( "state" | "contact" | "trace" | "verify" )
               | "kind" "=" ( "temporal" | "timeless" )
               | "role" "=" port_role ( "|" port_role )*
               | "tags" "=" policy_tag ( "|" policy_tag )*
               | "restrict" "=" restrict_flag ( "|" restrict_flag )*
               | "local_only" "=" BOOL
               | "allow_bypass" "=" BOOL
               | "allow_unfold" "=" BOOL
               | "state" "=" STRING
               | "sig_hint" "=" UINT
               | "decay_unit_sec" "=" UINT
               | "parent_decay_epochs" "=" UINT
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

### 3.1 Keyword Reference

| Category | Keywords | Corresponding `Lv.0` / `Lv.1` Bit |
| :--- | :--- | :--- |
| **`domain`** (`SpecRootDomain`) | `state` (root default; Active·Internal), `contact` (Active·External), `trace` (Passive·Observation), `verify` (Passive·Introspection); child spaces inherit parent domain when omitted | `RootDomain::{State, Contact, Trace, Verify}` |
| **`kind`** (`SpecTemporalKind`) | `temporal` (default), `timeless` | `TemporalKind::{Temporal, Timeless}` / `TOPOLOGY_FLAG_TIMELESS` |
| **`role`** (`SpecPortRole`) | `anchor`, `subspace`, `residual`, `temporal`, `timeless`, `topology_view` | `PORT_ROLE_*` (`0x3F`) |
| **`tags`** (`SpecPolicyTag`) | `secret`, `untrusted_in`, `egress_sink`, `destructive`, `pinned_guard`, `local_only` | `POLICY_TAG_*` (`0xCF`; bits `4..=5` reserved) |
| **`restrict`** (`SpecRestrict`) | `local_only`, `no_egress`, `ephemeral`, `pinned` | `RESTRICT_*` (`0x17`; bit `3` reserved) |
| **Resource digest** (`SpecHash`) | `blake3` (64 hex chars, normalized to lowercase; default), `sha256` (64 hex chars, normalized to lowercase; compat) | `0xFF03` / `0xFF01` |

---

## 4. Semantic Validation & `detach_local()` Rules

`validate_document` enforces fail-closed structural invariants:

1. **Non-empty & unique identifiers**: At least one `space` must exist; space names, top-level `resource` names, and per-space `port` / `lane` names must be unique (`SpecErrorKind::DuplicateName`).
2. **Valid references**: Every `parent`, `parent_port`, lane `ports`/`required` entry, and `uses` resource reference must resolve (`SpecErrorKind::UnknownReference`). Explicit port `slot` indices must lie in `0..16` with no collisions.
3. **Content-addressed digests & paths**: Every `resource` must specify a non-empty `path` (control bytes are rejected by the lexer; POSIX relative path confinement such as `..` and reserved Win32 names is enforced downstream by `liminika-runtime::path_policy` and `liminika-platform-fs`) and exactly one valid 64-character ASCII hexadecimal `blake3` or `sha256` digest, normalized to lowercase on parse (`SpecErrorKind::InvalidDigest`).
4. **No portable child beneath a `local_only` ancestor**: A portable child space placed under a `local_only` parent is unconditionally rejected (`SpecErrorKind::PortableUnderLocalParent`) so stripping local subtrees can never orphan a portable space. Similarly, a portable space cannot `observes` a `local_only` target (`SpecErrorKind::InvalidStructure`).
5. **Two-axis depth-bounded absence clocks & `Timeless` freeze**: Physical wall-clock absence decay (`decay_unit_sec > 0`) is permitted strictly at `depth <= 1` (root and direct depth-1 children). Spaces at `depth >= 2` must use discrete parent step-turn decay (`parent_decay_epochs`). Passive `kind = timeless` spaces cannot declare non-zero `decay_unit_sec` or `parent_decay_epochs`, and `decay_unit_sec > 0` cannot be combined with `parent_decay_epochs > 0` on the same space.
6. **Non-unfolding `observes` links**: Space-level (`observes = a | b`) and port-level (`port p { observes = a }`) cross-boundary links must reference existing distinct spaces (self-observation is rejected) without exceeding `16` ports per space.
7. **Four root domains & Active-only-cites-Active**: Every space resolves to one of four invariant root domains (`state` / `contact` = Active; `trace` / `verify` = Passive). Root spaces default to `state`; child spaces inherit their parent's resolved domain when `domain` is omitted. Both `liminika-spec` validation and `TopologyGraph::from_blueprint` (`GateEnvelope`) fail closed if an Active space has a Passive parent or `observes` a Passive target, eliminating observer effects while allowing Passive spaces to observe Active or Passive targets.
8. **Idempotent `detach_local()` & `render_canonical()`**: Calling `SpecDocument::detach_local()` removes every `local_only` subtree, `.lmnkl` `state` binding, and unreferenced resource while preserving resolved root domains and the portable graph's `TopologyGraph::public_base_crc32()` bit-for-bit. `render_canonical()` emits normalized `.lmnk` text that reparses idempotently.

---

## 5. Canonical Examples & CLI Commands

Three canonical specifications live in [`examples/spec/`](../../examples/spec/):

- [`examples/spec/composite_demo.lmnk`](../../examples/spec/composite_demo.lmnk): Multi-port, multi-lane hub with `fact_archive` (`pinned`), `egress_gateway` (`egress_sink`), and `history_local` (`local_only`, `.lmnkl` state).
- [`examples/spec/dialogue_space.lmnk`](../../examples/spec/dialogue_space.lmnk): Dialogue blueprint combining `active_dialogue`, `shared_reference`, and `confined_notes` (`local_only`).
- [`examples/spec/hierarchy_timescale.lmnk`](../../examples/spec/hierarchy_timescale.lmnk): Multi-timescale nested hierarchy combining depth `<= 1` physical clocks (`86400s -> 3600s` `decay_unit_sec`), depth `2` parent-turn decay (`parent_decay_epochs = 4`), a passive `kind = timeless` baseline, and a non-unfolding `observes` cross-boundary link (100% portable).

### CLI Workflow (`liminika-cli`)

`*.lmnkp` and `*.key` outputs are `.gitignore`-protected so local artifacts stay out of version control. Every subcommand (`init`, `check`, `inspect`, `keygen`, `pack`, `verify`) supports host-path-free `--json` output and deterministic exit codes (`0` success, `1` runtime/IO/parse, `2` usage, `3` policy/confinement/integrity/simulation):

```bash
# 0. Scaffold a starter public + local_only blueprint (requires --force to overwrite)
cargo run --locked -p liminika-cli -- init my_domain.lmnk

# 1. Validate and statically audit a .lmnk specification through TopologyGraph (or dry-run --simulate)
cargo run --locked -p liminika-cli -- check examples/spec/composite_demo.lmnk
cargo run --locked -p liminika-cli -- check examples/spec/composite_demo.lmnk --detach-local
cargo run --locked -p liminika-cli -- verify examples/spec/composite_demo.lmnk --simulate --steps 16

# 2. Emit write-only Mermaid diagram from TopologyGraph or space summary
cargo run --locked -p liminika-cli -- inspect examples/spec/composite_demo.lmnk --mermaid

# 3. Generate Ed25519 keys (--force required to overwrite), pack (BLAKE3 default, or --hash sha256), and verify
cargo run --locked -p liminika-cli -- keygen --secret dev.key --public dev.pub
cargo run --locked -p liminika-cli -- pack examples/spec/composite_demo.lmnk \
  --out composite_demo.lmnkp --detach-local --sign-key dev.key
cargo run --locked -p liminika-cli -- verify composite_demo.lmnkp --pubkey dev.pub --simulate

# 4. Pack a 100% portable blueprint with explicit SHA-256 compatibility option
cargo run --locked -p liminika-cli -- pack examples/spec/hierarchy_timescale.lmnk \
  --out hierarchy_sha256.lmnkp --hash sha256
cargo run --locked -p liminika-cli -- verify hierarchy_sha256.lmnkp
```
