# LiminiKa Declarative DSL Specification (`.lmnk`, `v0.6.0`)

## 1. Scope & Implementation Status

The `liminika-dsl` crate (`src/dsl/`) implements a zero-dependency recursive-descent lexer, parser, AST, semantic validator, composite-space compiler, and Mermaid renderer for `.lmnk` specification files (`parse_and_validate_lmnk`).

- **Implemented**:
  - Parsing and semantic validation of `space` (recursive composite space trees with `kind`, `restrict`, `overlay`, `source`, `weight`), `target`, `persona` (`extends`, `attractors` with `attract` / `repel`), and `session` (`using`, optional `on`, optional `mode`).
  - Compilation of `space` declarations into normalized public-prefix / local-suffix `CompiledSpacePlan` topologies, 128-byte `LiminalSpaceMap` binary descriptors, Mermaid graphs (`liminika check --mermaid`), portable `.lmnkp` packages (`liminika pack --detach-local`), and compiled `.lmnkc` caches (`liminika bake`).
- **Current scope note**: Direct persona/attractor text compilation from `.lmnk` remains separate from `space` packaging; corpus attractors are currently baked via `liminika bake` from evaluation fixtures or `.lmnkp` packages.

---

## 2. Lexical Rules & Resource Bounds

### 2.1 Comments & Tokens

- **Line comments**: Both `# ...` and `// ...` skip to the next `\n`.
- **Whitespace**: ASCII whitespace separates tokens.
- **Punctuation**: `{`, `}`, `@`, `=`, `|`.
- **Identifiers**: Start with `[A-Za-z_]` followed by zero or more `[A-Za-z0-9_-]`.
- **String literals**: Enclosed in double quotes `"..."` on a single line. Embedded newlines, NUL (`0x00`), ASCII control bytes (`< 0x20`), and DEL (`0x7F`) are rejected.
- **Numeric literals**: Optional leading `-`, digits with optional decimal point and scientific exponent (`e`/`E` with optional `+`/`-`), parsed as finite `f32`. Non-finite values (e.g., `1e50`) are rejected.

### 2.2 Hard Parser & Validator Limits

| Constant | Limit | Enforced At |
| :--- | ---: | :--- |
| `LMNK_DSL_MAX_INPUT_BYTES` | `1,048,576` B (`1 MiB`) | Lexer (`tokenize`) |
| `LMNK_DSL_MAX_TOKENS` | `65,536` tokens | Lexer (`push_token`) |
| `LMNK_DSL_MAX_DECLARATIONS` | `256` top-level declarations | Parser & Validator |
| `LMNK_DSL_MAX_RULES_PER_PERSONA` | `1,024` combined `attract` + `repel` rules | Parser & Validator |
| `LMNK_DSL_MAX_SPACE_DEPTH` | `16` nested `space` levels | Parser (`parse_space_decl`) |
| `MAX_COMPOSITE_SPACES` | `16` total slots per flattened `space` tree | Space Compiler & `LiminalSpaceMap` |

---

## 3. Grammar & AST

A `.lmnk` file consists of one or more top-level declarations (`Declaration::{Space, Target, Persona, Session}`). Empty files are rejected.

```ebnf
program        := declaration+ ;
declaration    := space_decl | target_decl | persona_decl | session_decl ;

space_decl     := "space" IDENT "{" space_item* "}" ;
space_item     := "kind" "=" space_kind ( "|" space_kind )*
                | "restrict" "=" space_restrict ( "|" space_restrict )*
                | "overlay" "=" IDENT
                | "source" "=" STRING
                | "weight" "=" NUMBER
                | space_decl ;

space_kind     := "source" | "sink" | "composite" | "external_io" | "mutable" | "neural" ;
space_restrict := "local_only" | "no_egress" | "immutable" | "pinned" | "ephemeral" | "private" ;

target_decl    := "target" IDENT "{" target_field* "}" ;
target_field   := "model" "=" STRING
                | "vram_budget_mb" "=" NUMBER
                | "export" "=" STRING ;

persona_decl   := "persona" IDENT [ "extends" STRING ] "{" [ attractors_blk ] "}" ;
attractors_blk := "attractors" "{" rule* "}" ;
rule           := "attract" STRING "@" NUMBER
                | "repel" STRING "@" NUMBER ;

session_decl   := "session" IDENT "using" IDENT [ "on" IDENT ] "{" [ "mode" "=" IDENT ] "}" ;
```

### 3.1 `space` Capability & Monotonic Restriction Keywords

- **`kind` (`SpaceKind`)**:
  - `source`: Emits readings or payloads into its parent scope.
  - `sink`: Consumes readings or feedback from its parent scope.
  - `composite`: Aggregates nested child spaces.
  - `external_io`: Crosses an external I/O or network boundary (subject to `no_egress` aperture checks).
  - `mutable`: Permits in-place or differential state updates.
  - `neural`: Hosts a neural steering runtime.
- **`restrict` (`SpaceRestrict`, monotonic bitwise OR across parent/child hierarchy)**:
  - `local_only`: Strictly local slot placed in the local suffix (`public_count..space_count`); excluded from portable `.lmnkp` packages.
  - `no_egress`: Data tainted with this bit cannot cross `external_io` apertures (`LMNK_ERR_EGRESS_BLOCKED`).
  - `immutable`: Rejects incoming mutations.
  - `pinned`: Host-pinned against `Ego` reject overrides (reject-side veto only; pull-side steering remains permitted).
  - `ephemeral`: Runtime state and derived artifacts cannot be persisted to disk (`LMNK_ERR_EPHEMERAL_PERSIST_DENIED`).
  - `private`: Shorthand alias expanding to `local_only | no_egress`.

### 3.2 AST Types (`src/dsl/src/ast.rs`)

- **`SpaceDecl`**: `name: String`, `kinds: Vec<SpaceKind>`, `restricts: Vec<SpaceRestrict>`, `overlay_target: Option<String>`, `source_path: Option<String>`, `weight: Option<f32>` (in `[0.0, 1.0]`, default `1.0`), `children: Vec<SpaceDecl>`.
- **`TargetDecl`**: `name: String`, `model_path: String`, `vram_budget_mb: u32`, `export_path: String`.
- **`PersonaDecl`**: `name: String`, `parent_preset: Option<String>`, `attractors: AttractorsBlock` (`attract_rules`, `repel_rules`).
- **`SessionDecl`**: `name: String`, `persona_ref: String`, `target_ref: Option<String>`, `mode: Option<String>`.
- **`CompiledDslProgram`**: Validated summary grouping `spaces`, `targets`, `personas`, and `sessions`.

---

## 4. Semantic Validation & Normalization Rules (`compile_lmnk_declarations`)

1. **Non-empty specification**: The program must contain at least one `space`, `persona`, or `session` declaration (a `target`-only file is rejected).
2. **Unique names & fields**:
   - Declaration names must be unique within each namespace (`space`, `target`, `persona`, `session`) and across all nodes inside a `space` tree.
   - Duplicate fields inside `space`, `target`, `persona`, or `session` are rejected.
3. **Composite space ordering & overlays**:
   - A `space` tree flattens into at most `16` slots ordered canonically with all public slots (`0..public_count`) before local-only slots (`public_count..space_count`), preserving an invariant `public_base_crc32` regardless of attached local overlays.
   - `overlay = <space_name>` must resolve to an existing non-self public `immutable` space inside the same tree.
   - `weight`, when specified, must be finite and within `[0.0, 1.0]`.
4. **Numeric constraints**:
   - `vram_budget_mb` must be a finite integer in `1..=65536`.
   - Every `attract` and `repel` weight must be finite and strictly positive (`> 0.0`).
5. **Path & string sanitization**:
   - Paths (`space.source`, `target.model`, `target.export`, `persona.extends`, `attract` source path) must be non-empty, free of ASCII control bytes (`< 0x20`, `0x7F`), and must not contain any `..` path traversal segment.
   - `repel` target patterns must be non-empty after trimming and free of ASCII control bytes.
6. **Reference resolution**:
   - Every `session ... using <Persona>` must reference a `persona` declared in the same program.
   - Every optional `session ... on <Target>` must reference a `target` declared in the same program.

---

## 5. Verified Examples & CLI Workflow

Composite space specification from [`examples/dsl/composite_demo.lmnk`](../../examples/dsl/composite_demo.lmnk):

```text
// name: examples/dsl/composite_demo.lmnk
// SPDX-License-Identifier: MIT OR Apache-2.0

space answer {
    kind = composite | source | sink
    weight = 1.0

    space llm {
        kind = neural | source | sink
        weight = 1.0
    }

    space db_fact {
        kind = source
        restrict = immutable
        weight = 1.0
    }

    space web_search {
        kind = external_io | source | sink
        weight = 1.0
    }

    space history_local {
        kind = source | sink | mutable
        restrict = private
        overlay = db_fact
        weight = 1.0
    }
}
```

Validate, render Mermaid, detach local spaces into a portable `.lmnkp` package, and bake a `.lmnkc` cache:

```bash
cargo run --locked -p liminika-cli -- check examples/dsl/composite_demo.lmnk --mermaid
cargo run --locked -p liminika-cli -- pack examples/dsl/composite_demo.lmnk containers/composite_demo.lmnkp --detach-local --hash-only
cargo run --locked -p liminika-cli -- verify containers/composite_demo.lmnkp --require-hash
cargo run --locked -p liminika-cli -- bake containers/composite_demo.lmnkp containers/composite_demo.lmnkc --hash-only
cargo run --locked -p liminika-cli -- inspect containers/composite_demo.lmnkc
```

Persona/session validation example ([`examples/dsl/limina_poc.lmnk`](../../examples/dsl/limina_poc.lmnk)):

```bash
cargo run --locked -p liminika-cli -- check examples/dsl/limina_poc.lmnk
```
