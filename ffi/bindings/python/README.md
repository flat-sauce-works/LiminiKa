# LiminiKa Python FFI Bindings (`liminika_ffi`)

Zero-`pip`, standard-library-only (`ctypes`, Python `>= 3.10`) bindings over the LiminiKa
pure-kernel C-ABI (ABI version `0.11.0` / `0x00000B00` per
[`abi_manifest.json`](../../abi_manifest.json), independent of Rust workspace crate SemVer;
`liminika_ffi` shared library, 18 exports, 36 PODs).

> [!IMPORTANT]
> **Scope and Confinement Boundaries**
> 1. **Stateless kernel surface only**: This package directly binds the stateless `Lv.0..=Lv.2`
>    pure kernel C-ABI (`liminika-ffi`). Stateful multi-space `Runtime` orchestration,
>    `.lmnk` blueprint compilation, and encrypted `.lmnkl` slot persistence remain in the Rust
>    `Runtime` / `liminika-kit` layer.
> 2. **CPython GC heap scrubbing boundary**: CPython `bytes`, `str`, and heap objects cannot be
>    deterministically zero-scrubbed before garbage collection. Keep secret key material and
>    OS-isolated confidential persistence inside the Rust `Runtime` / `platform/` process boundary.

## Prerequisites

1. Build the `liminika-ffi` shared library:

```bash
cargo build --locked --release -p liminika-ffi
```

2. Point `PYTHONPATH` to `ffi/bindings/python` (no `pip` install or native extension build is
   required). Pass an explicit absolute path to the shared library via `lib_path=...` or
   `LMNK_FFI_LIB` (bare relative library names are rejected fail-closed); when both are
   omitted, the loader automatically resolves the repository's `target/release/` absolute path
   (falling back to `target/debug/`).

## Quickstart

### Width-4 Shadow Arbitration (`PublicOnly` vs. `Confined`)

```python
from liminika_ffi import (
    LMNK_SHADOW_BRANCH_FLAG_CONFINED,
    Lacuna,
    ShadowArbiter,
    ShadowBranch,
)

arbiter = ShadowArbiter()
verdict = arbiter.select_public(
    [
        ShadowBranch(Lacuna.INTERIOR, cost=50, branch_tag=100),
        ShadowBranch(Lacuna.EXTERIOR, cost=10, branch_tag=200),
    ]
)
assert verdict.selected_slot == 0 and verdict.outcome_lacuna == Lacuna.INTERIOR

confined_verdict = arbiter.select_confined(
    [
        ShadowBranch(
            Lacuna.INTERIOR,
            cost=7,
            branch_tag=777,
            flags=LMNK_SHADOW_BRANCH_FLAG_CONFINED,
        )
    ]
)
assert confined_verdict.selected_branch_tag == 777
```

### 64B-Aligned `LMNK` Binary Container I/O

```python
from liminika_ffi import (
    ContainerCodec,
    LMNK_CONTAINER_FLAG_SNAPSHOT,
    LMNK_CONTAINER_PROFILE_STATE,
    LMNK_SECTION_KERNEL_STATE,
)

codec = ContainerCodec()
blob = codec.write(
    LMNK_CONTAINER_PROFILE_STATE,
    LMNK_CONTAINER_FLAG_SNAPSHOT,
    [(LMNK_SECTION_KERNEL_STATE, b"\x01\x00\x02\x03" * 5)],
)
report = codec.verify(blob)
section = codec.find_section(blob, LMNK_SECTION_KERNEL_STATE)
assert report.section_count == 1 and section.payload == b"\x01\x00\x02\x03" * 5
```

### Minimal Public Default Evaluation

```python
from liminika_ffi import Lacuna, eval_public_default

pulse = eval_public_default([Lacuna.INTERIOR, Lacuna.EXTERIOR], locality_sig=0x11223344)
assert pulse.lacuna == Lacuna.EXTERIOR
```

## Architecture and Verification

- Layer 1 ([`_abi.py`](./liminika_ffi/_abi.py)): 1:1 native `ctypes.Structure` definitions for all
  36 PODs, 16 status codes, constants, and `ctypes.CDLL` loader verified against
  [`abi_manifest.json`](../../abi_manifest.json).
- Layer 2 ([`__init__.py`](./liminika_ffi/__init__.py)): Thin, zero-logic, thread-safe wrappers
  with strict Python type/range/buffer guards and band-typed `LmnkError` exceptions.
- Adversarial test suite ([`test_adversarial.py`](./tests/test_adversarial.py)):

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=ffi/bindings/python \
  python3 -B -m unittest discover -s ffi/bindings/python/tests -v
```

See [`c_abi_spec.md`](../../../docs/specs/c_abi_spec.md) for the normative C-ABI contract.
