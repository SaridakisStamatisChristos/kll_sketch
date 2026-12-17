# kll-sketch — KLL Streaming Quantile Sketch for Python

A high-integrity, mergeable **KLL quantile sketch** for Python with reproducible seeded
randomness, exact extrema, strict versioned serialization, rank-space validation, zero
runtime dependencies, and an optional **resident C++17 / SIMD acceleration backend**.

Version **3.2.4** adds native wheels for Python 3.15, rejects text such as `"3.5"`
where numbers are expected, makes `validate()` work under `python -O`, and publishes
fair, re-measured Apache benchmark figures. Since 3.2.3, `pip install kll-sketch` gets
the prebuilt C++ backend on mainstream platforms. The public `KLL` API and `KLL2` wire
format are unchanged.
Pure Python remains the canonical semantic reference/fallback: removing or disabling
the extension changes performance, not the public contract.

Install the current public release from [PyPI](https://pypi.org/project/kll-sketch/):

```bash
pip install kll-sketch
```

Since 3.2.3, PyPI also carries prebuilt native wheels for CPython
3.10–3.15 on Linux (x86_64/aarch64, glibc and musl), Windows x86_64, and macOS
(Intel and Apple silicon), so `pip install` gets the C++ backend with no compiler on
those platforms. Everywhere else, pip falls back to the pure-Python wheel. Check which
backend you have with `kll_sketch.native_backend_info()`.

## Highlights

- deterministic SplitMix64 compaction with seeded reproducibility;
- exact external minimum/maximum and exact represented mass;
- mergeable KLL hierarchy with inherited `min_k` quality tracking;
- checksummed `KLL2` serialization plus historical `KLL1` read compatibility;
- batched quantile/rank/CDF/PMF queries and positive integer weighted updates;
- persistent resident native state for ingestion, queries, and merges;
- exact-sequence, structurally preflighted resident merge compaction;
- direct CPython C-level hot query/merge dispatch with canonical fallbacks;
- runtime-dispatched AVX2 finite/extrema scanning on supported GCC/Clang x86 builds;
- deterministic, byte-for-byte Python/native KLL2 parity tests;
- pure Python support on Python 3.10–3.15 across Linux, macOS, and Windows;
- self-hosted PEP 517 build backend with no runtime dependency and no third-party native
  build framework.

## When to use kll-sketch

Use `kll-sketch` when you need approximate quantiles or percentiles from a stream or a
very large dataset without retaining every observation. It provides bounded-memory
estimates for medians and tail percentiles, and its mergeable sketches fit distributed
or partitioned data pipelines.

The canonical pure-Python implementation has zero runtime dependencies. An explicit
seed provides deterministic, reproducible behavior for tests and repeatable analyses,
while an optional C++17/SIMD backend accelerates supported workloads without changing
the public contract. For small in-memory datasets that require exact order statistics,
an exact sort is usually the more appropriate choice.

## kll-sketch and Apache DataSketches

Both projects provide mergeable KLL quantile sketches, but their Python packaging and
project scope differ. This compact table is for orientation, not a performance claim.

| Attribute | kll-sketch | Apache DataSketches KLL |
| --- | --- | --- |
| KLL quantile sketch | Yes | Yes |
| Mergeable sketches | Yes | Yes |
| Python package scope | Focused KLL implementation | Broader sketch library that includes KLL |
| Canonical runtime path | Pure Python with zero runtime dependencies | Compiled `datasketches` package |
| Native acceleration | C++17/SIMD backend, prebuilt PyPI wheels for mainstream platforms | Native code supplied through the package |
| Explicit reproducibility contract | User-supplied seed with deterministic semantics | Not evaluated here |
| Serialization | Versioned KLL1/KLL2 support | Separate Apache format; wire compatibility is not claimed |

For measured, workload-scoped results—including points where Apache wins—see
[Apache DataSketches KLL performance evidence](#apache-datasketches-kll-performance-evidence).

## Quick start

```python
from kll_sketch import KLL, native_backend_info

sk = KLL(capacity=200, rng_seed=7331)
sk.extend([1, 5, 2, 9, 3, 6, 4, 8, 7])

print(sk.median())
print(sk.quantiles_at([0.1, 0.5, 0.9]))
print(sk.normalized_rank(5))
print(sk.min_value, sk.max_value)
print(native_backend_info())
```

Merge and validate:

```python
a = KLL(200, rng_seed=1)
b = KLL(200, rng_seed=2)
a.extend(range(10_000))
b.extend(range(10_000, 20_000))
a.merge(b)
a.validate()
```

Strict round-trip serialization:

```python
blob = a.to_bytes()
restored = KLL.from_bytes(blob)
assert restored.to_bytes() == blob
```

Version 3.2.4 does **not** introduce a new serialization format.

## Public API

| API | Meaning |
| --- | --- |
| `add(x, weight=1)` | Insert one value or a positive integer-weighted value |
| `extend(xs)` / `update_many(xs)` | Bulk ingestion |
| `quantile(q)` / `quantiles_at(qs)` | Single or batched quantile queries |
| `quantiles(m)` / `median()` | Equal-mass cuts / median |
| `rank(x)` / `ranks(xs)` | Approximate absolute rank queries |
| `normalized_rank(x)` | Rank divided by represented mass |
| `cdf(xs)` / `pmf(cuts)` | Distribution queries |
| `merge(other)` | Merge another sketch without changing destination `k` |
| `normalized_rank_error()` | Empirical normalized-rank error model |
| `quantile_lower_bound/upper_bound` | Error-model-derived bounds |
| `to_bytes()` / `from_bytes()` | Strict KLL2 serialization / KLL1+KLL2 reading |
| `validate()` / `debug_state()` | Structural diagnostics |
| `native_available()` / `native_enabled()` | Native backend state |
| `native_backend_info()` | Compiler/SIMD/backend diagnostics |
| `set_native_enabled(bool)` | Process-local backend switch |

`KLLSketch` remains a direct alias of `KLL`. See [`docs/api.md`](docs/api.md) for the
stable signatures and edge semantics.

## Accuracy model

KLL controls **rank error**, not value-space distance. The implementation exposes the
established empirical model:

```text
single-sided:  2.296 / k^0.9723
PMF:           2.446 / k^0.9433
```

Representative single-sided characterization:

| k | Approx. normalized rank error |
|---:|---:|
| 100 | 2.61% |
| 200 | 1.33% |
| 400 | 0.68% |
| 800 | 0.35% |

These are engineering characterization values, not deterministic per-instance bounds.
See [`docs/algorithm.md`](docs/algorithm.md) and
[`docs/benchmarks.md`](docs/benchmarks.md).

## Native engine

The optional extension uses the **CPython C API + C++17** directly. It does not require
pybind11, Cython, NumPy, setuptools, Meson, or scikit-build.

### Resident state and merge engine

Compatible sketches can keep an opaque C++ state resident across hot operations instead
of reconstructing native vectors from Python lists on every call. The native state
preserves level capacities, lazy-compaction policy, SplitMix64 bit consumption,
signed-zero ordering rules, retained accounting, exact extrema, and serialized state.

The v3.2 merge path includes structural preflight, compaction-aware raw-write elision,
pre-recorded exact compaction sequencing, cached `min_k` synchronization, and direct
resident-to-resident dispatch. Empty-destination adoption deliberately retains the
destination RNG state and compaction count so later evolution remains identical to the
Python reference.

The query path keeps a mutation-invalidated weighted query view in C++ and uses direct
C-level batched quantile dispatch. Unsupported semantics—including represented mass
beyond exact binary64 integer rank representation—fall back to the canonical Python
path.

### SIMD policy

On GCC/Clang x86 builds, compatible contiguous native-`double` buffers use a
runtime-dispatched **AVX2** finite/extrema scan when AVX2 is available. The extension is
not globally compiled with `-mavx2`; unsupported CPUs retain the scalar path. Non-x86
and current MSVC builds use scalar scanning while retaining the C++ state engine.

```python
from kll_sketch import native_backend_info
print(native_backend_info())
```

See [`docs/native.md`](docs/native.md) for the exact compatibility and synchronization
contract.

## Build and package

Pure source checkout:

```bash
python -m pip install .
```

Build the default universal wheel:

```bash
python -m pip wheel .
# kll_sketch-3.2.4-py3-none-any.whl
```

Build the optional native extension in a checkout:

```bash
python -m kll_sketch._native_build
python -c "from kll_sketch import native_backend_info; print(native_backend_info())"
```

Or build an explicit platform-local native wheel:

```bash
python -m pip wheel . --config-settings native=true
```

Release native wheels are built, repaired, and tested by
`.github/workflows/wheels.yml` (cibuildwheel); the test step fails unless the installed
wheel actually loads the native backend.

A C++17 compiler and Python development headers are required for native compilation.
Runtime native wheels exclude native implementation sources/build helpers; the source
distribution retains those sources plus release/research metadata (`CITATION.cff`,
`CONTRIBUTING.md`, and `SECURITY.md`). Force pure Python with
`KLL_SKETCH_DISABLE_NATIVE=1` or `set_native_enabled(False)`.

## Apache DataSketches KLL performance evidence

Apache DataSketches `kll_doubles_sketch` is the primary peer comparison. Measurements
use public APIs, identical input arrays/`k`, repeated paired trials, and pinned peer
versions. **Every number below is a characterization of the stated GitHub-hosted runner
and workload—not a portable performance guarantee.**

Focused gate: Ubuntu 24.04 GitHub-hosted runner, CPython 3.13.18, Apache DataSketches
5.2.0, `N=250,000`, `k=200`, seven distributions, eight merge shards (kll-sketch 3.2.3,
[run 50134394819](https://github.com/SaridakisStamatisChristos/kll_sketch/actions/runs/50134394819)):

| Metric | kll-sketch 3.2.3 native | Apache KLL | Relative result |
| --- | ---: | ---: | ---: |
| Geometric-mean bulk ingestion | 39.48 M updates/s | 38.36 M updates/s | **1.029×** |
| Repeated batched quantile query | 0.249 µs | 0.340 µs | **1.365× speed** |
| Repeated 8-way merge | 33.53 µs | 36.48 µs | **1.088× speed** |
| Serialized bytes | 4,933 | 4,864 | Apache ~1.4% smaller |

Both implementations receive the identical, prebuilt quantile tuple in the timed query
loop. Before 3.2.3 the benchmark rebuilt Apache's query list on every call, which
inflated the published query ratio (1.493×); the figures above replace it.

A separate fresh-destination gate amplified each measurement over 128 destinations and
alternated implementation order over 31 paired trials:

| Metric | kll-sketch 3.2 native (merge path unchanged in 3.2.3) | Apache KLL |
| --- | ---: | ---: |
| Median fresh 8-way merge | **32.61 µs** | 34.31 µs |
| Paired trials won | **30 / 31** | 1 / 31 |
| Median speed ratio | **1.049×** | — |

### Multi-`N` / multi-`k` release matrix

A broader run on Ubuntu 24.04 / CPython 3.13.18 with NumPy 2.5.2 and Apache
DataSketches 5.2.0 (kll-sketch 3.2.3,
[run 50134411571](https://github.com/SaridakisStamatisChristos/kll_sketch/actions/runs/50134411571))
swept `N={50k,250k,1m}` and `k={100,200,400,800}` over uniform, normal, and
duplicate-heavy inputs (three paired trials per cell):

- ingestion was faster in **9/12** `(N, k)` cells (up to 1.109×); the other three were
  0.963×–0.997× Apache;
- repeated batched quantile queries were faster in **12/12** cells, by
  **1.27×–1.37×**;
- serialized footprint stayed within **-3.0% to +2.5%** of Apache, depending on the cell;
- worst observed rank error was lower for kll-sketch in 3/12 cells and for Apache in
  9/12; with three trials per cell this is noisy, and the matrix is not evidence of
  accuracy dominance by either implementation.

Sharded merge scaling at `N=250,000`, `k=200` showed the trade-off directly:

| Shards | kll-sketch | Apache KLL | kll-sketch / Apache speed |
| ---: | ---: | ---: | ---: |
| 2 | 4.31 µs | 4.31 µs | 0.999× (parity) |
| 4 | 11.99 µs | **10.31 µs** | **0.860×** |
| 8 | **24.43 µs** | 27.70 µs | **1.134×** |
| 16 | **44.44 µs** | 48.44 µs | **1.090×** |
| 32 | **81.28 µs** | 91.15 µs | **1.121×** |

So the defensible release claim is intentionally bounded: **on the tested runner and
workloads, kll-sketch was consistently faster for repeated batched quantile queries
(about 1.3–1.4×), usually faster for ingestion, and faster for three of five measured
shard counts; Apache won the 4-shard merge point and 2 shards was a tie.** Serialized
footprint and stochastic rank error were competitive rather than uniformly superior.

Reproduce the focused evidence:

```bash
python -m pip install numpy==2.5.2 datasketches==5.2.0
python -m kll_sketch._native_build
python benchmarks/competitive_kll_focus.py
python benchmarks/competitive_kll_cold_merge.py
```

For release-grade breadth, `benchmarks/competitive_kll_matrix.py` sweeps
`N={50k,250k,1m}`, `k={100,200,400,800}`, and merge shards `{2,4,8,16,32}` by default,
emitting JSON/CSV artifacts with the exact source commit and GitHub run id. See
[`docs/benchmarks.md`](docs/benchmarks.md). The workflow
`.github/workflows/benchmark-matrix.yml` preserves those artifacts; it is
characterization, not a noisy third-party timing merge gate.

## Performance-regression CI

`benchmarks/performance_regression.py` provides the stable performance gate. It compares
resident native execution against the pure-Python reference in the same process on
identical deterministic fixtures and separately covers ingestion, repeated batched
queries, and multi-shard merge. It also requires exact pure/native serialized-state
parity for the benchmark fixtures.

This design catches substantial native regressions without pretending that absolute
shared-runner microseconds are stable across machines.

## Validation and CI

```bash
python -m pip install -r kll_sketch/requirements-test.txt
python -m pytest -q kll_sketch/tests --cov=kll_sketch --cov-report=term-missing
```

The release validation surface includes:

- pure Python: Linux/macOS/Windows × Python 3.10–3.15;
- native C++: Linux/macOS/Windows on representative supported versions;
- native/Python byte-level state parity and deterministic RNG evolution;
- strict KLL1/KLL2 serialization and hostile-input behavior;
- invalid-input fallback, one-shot iterator safety, and signed-zero stability;
- enormous-rank (`n > 2**53`) query fallback;
- universal pure wheel, explicit native wheel, and offline source-install gates;
- rank-space accuracy regression and same-process native performance regression;
- focused Apache KLL, robust fresh-merge, and multi-`k`/multi-`N` release evidence;
- pre-tag release artifact build/content/install verification.

See [`docs/production-readiness.md`](docs/production-readiness.md) and
[`docs/release-checklist.md`](docs/release-checklist.md).

## Weighted updates

Positive integer weights are represented through binary level placement. Total
represented mass remains exact. Applications requiring the ordinary unweighted KLL
statistical model should ingest observations individually; a weighted stream can have a
different compaction history from replaying an expanded interleaved stream.

## Security, contributing, and citation

- Security model/reporting: [`SECURITY.md`](SECURITY.md)
- Contribution/benchmark rules: [`CONTRIBUTING.md`](CONTRIBUTING.md)
- Citation metadata: [`CITATION.cff`](CITATION.cff)
- v3.2.4 release notes: [`docs/release-notes-v3.2.4.md`](docs/release-notes-v3.2.4.md)
- v3.2.3 release notes: [`docs/release-notes-v3.2.3.md`](docs/release-notes-v3.2.3.md)
- v3.2.2 release notes: [`docs/release-notes-v3.2.2.md`](docs/release-notes-v3.2.2.md)
- v3.2.1 release notes: [`docs/release-notes-v3.2.1.md`](docs/release-notes-v3.2.1.md)
- v3.2.0 release notes: [`docs/release-notes-v3.2.0.md`](docs/release-notes-v3.2.0.md)

`CITATION.cff` intentionally contains no DOI until a real archival DOI exists. The
repository is prepared for a Zenodo archive of the tagged GitHub release.

## Compatibility notes for 3.2.4

- Python 3.10–3.15 are supported; 3.15 is new in this release.
- `KLLSketch is KLL` remains true.
- KLL2 serialization is unchanged and KLL1 remains readable.
- deterministic seeded semantics and Python/native parity are preserved.
- native acceleration is optional; unsupported inputs route through canonical fallback.
- PyPI carries CPython 3.10–3.15 native wheels for Linux, Windows, and macOS; the pure
  `py3-none-any` wheel and the source distribution remain as fallbacks.
- **behaviour change:** `str`, `bytes`, and `bytearray` values, weights, and
  probabilities now raise `TypeError`. Previously `add("3.5")` was parsed as `3.5`.
  Convert text explicitly with `float(...)` if you relied on that.
- `validate()` raises `AssertionError` with a message when an invariant fails, including
  under `python -O`.
- `copy.copy`, `copy.deepcopy`, and `pickle` produce independent copies on both backends
  (since 3.2.3); integer weights are exact, including above `2**53`.

## References

- Zohar Karnin, Kevin Lang, Edo Liberty, **Optimal Quantile Approximation in Streams**,
  FOCS 2016.
- Apache DataSketches KLL implementations and characterization methodology.

## License

Apache License 2.0.
