# v3.2.4 release notes

Release target: `v3.2.4`

## What changed

### Python 3.15

CPython 3.15 is supported and tested in CI with both the pure-Python and native
backends. PyPI carries native wheels for 3.15 on every wheel platform: Linux x86_64 and
aarch64 (glibc and musl), Windows x86_64, and macOS x86_64 and arm64.

### Text is rejected where numbers are expected (behaviour change)

`str`, `bytes`, and `bytearray` now raise `TypeError` when passed as a value, a weight,
or a probability. Previously `float()` parsed them, so `add("3.5")` silently added 3.5.
Convert text explicitly with `float(...)` if your code relied on this.

### `validate()` works under `python -O`

`validate()` now uses explicit checks that raise `AssertionError` with a message
describing the broken invariant. The previous bare `assert` statements were removed by
`python -O`, so validation silently did nothing in optimized mode.

### Fair Apache benchmark figures

The Apache comparison now passes both implementations the identical prebuilt quantile
tuple. The earlier benchmark rebuilt Apache's query list inside the timed loop and
overstated the query advantage (1.493×). Re-measured on GitHub's Ubuntu 24.04 runner:

- batched queries: **1.365×** (focused), **1.27×–1.37×** across the 12-cell matrix;
- ingestion: 1.029× (focused), faster in 9/12 matrix cells;
- merge: 1.088× (focused); faster at 3 of 5 shard counts, Apache faster at 4 shards,
  2 shards a tie.

## Compatibility

- The public `KLL` / `KLLSketch` API is unchanged apart from rejecting text inputs.
- KLL2 serialization is unchanged; KLL1 remains readable.
- Deterministic seeded Python/native state parity is preserved.
- Python 3.10–3.15 are supported.
