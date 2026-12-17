# v3.2.3 release notes

Release target: `v3.2.3`

## What changed

### Native wheels on PyPI

Until now PyPI carried only the pure-Python wheel, so `pip install kll-sketch` ran the
reference implementation and the C++ backend needed a local compiler. 3.2.3 publishes
prebuilt native wheels for CPython 3.10–3.14 on:

- Linux x86_64 and aarch64, glibc (manylinux) and musl (musllinux);
- Windows x86_64;
- macOS x86_64 and arm64.

Each wheel is built on hardware of its own architecture by `.github/workflows/wheels.yml`,
installed, and tested with the native backend required to load. Other platforms and
interpreters keep receiving the pure `py3-none-any` wheel.

### Fixes

- Native resident merges re-read the source sketch's `min_k` before inheriting it. A
  stale cached value could previously survive a Python-fallback merge, giving a looser
  `min_k`, an under-reported `normalized_rank_error()`, and serialized bytes that
  differed from the pure-Python reference.
- `copy.copy`, `copy.deepcopy`, and `pickle` produce independent, exact copies on both
  backends. Pickling goes through the KLL2 format.
- Integer weights are taken exactly; weights above `2**53` were previously rounded.

## Compatibility

- The public `KLL` / `KLLSketch` API is unchanged.
- KLL2 serialization is unchanged; KLL1 remains readable.
- Deterministic seeded Python/native state parity is preserved.
- Python 3.10+ remains supported.
