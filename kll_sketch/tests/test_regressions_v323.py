"""Regression tests for defects found in the v3.2.2 audit.

Each test runs against whichever backend is active, so CI covers both the
pure-Python job and the native job.
"""

from __future__ import annotations

import copy
import pickle

import pytest

from kll_sketch import KLL, native_available, native_enabled, set_native_enabled


def _estimation(k: int, seed: int, *, via_iterator: bool = False) -> KLL:
    sketch = KLL(k, rng_seed=seed)
    data = [float(i) for i in range(2_000)]
    sketch.extend(iter(data) if via_iterator else data)
    return sketch


def _chained_merge_scenario() -> tuple[KLL, KLL]:
    # b is resident and tightened twice: once through the native fast path and
    # once through the Python fallback (an iterator-built source).
    b = KLL(200, rng_seed=2)
    b.extend([float(i) for i in range(5_000)])
    c = _estimation(57, 5)
    b.merge(_estimation(57, 3))
    b.merge(_estimation(40, 4, via_iterator=True))
    c.merge(b)
    return b, c


def test_chained_merge_inherits_tightest_min_k() -> None:
    b, c = _chained_merge_scenario()
    assert b.min_k == 40
    assert c.min_k == 40
    assert KLL.from_bytes(c.to_bytes()).min_k == 40


def test_empty_destination_inherits_refreshed_min_k() -> None:
    b = KLL(200, rng_seed=2)
    b.extend([float(i) for i in range(5_000)])
    b.merge(_estimation(57, 3))
    b.merge(_estimation(40, 4, via_iterator=True))
    fresh = KLL(200, rng_seed=9)
    fresh.merge(b)
    assert fresh.min_k == 40


@pytest.mark.skipif(not native_available(), reason="native extension is not built")
def test_chained_merge_native_matches_pure_bytes() -> None:
    previous = native_enabled()
    try:
        set_native_enabled(False)
        _, pure = _chained_merge_scenario()
        pure_bytes = pure.to_bytes()
        set_native_enabled(True)
        _, native = _chained_merge_scenario()
        assert native.to_bytes() == pure_bytes
    finally:
        set_native_enabled(previous)


def _filled() -> KLL:
    sketch = KLL(200, rng_seed=1)
    sketch.extend([float(i) for i in range(10_000)])
    return sketch


@pytest.mark.parametrize("make_copy", [copy.copy, copy.deepcopy, lambda s: pickle.loads(pickle.dumps(s))])
def test_copies_are_independent_and_exact(make_copy) -> None:
    original = _filled()
    reference = _filled()  # identical seed and data: the expected unchanged state
    duplicate = make_copy(original)
    assert duplicate is not original

    # Mutate the copy before anything syncs either object, so any shared
    # resident state would be observed by the original.
    duplicate.extend([1e9] * 5_000)
    duplicate.merge(_filled())

    assert original.to_bytes() == reference.to_bytes()
    assert original.n == 10_000
    assert original.max_value == 9_999.0
    assert original.quantile(1.0) == 9_999.0
    original.validate()
    duplicate.validate()
    assert duplicate.n == 25_000
    assert make_copy(reference).to_bytes() == reference.to_bytes()


def test_pickle_preserves_future_evolution() -> None:
    original = _filled()
    restored = pickle.loads(pickle.dumps(original, protocol=pickle.HIGHEST_PROTOCOL))
    tail = [float(i) * 0.5 for i in range(3_000)]
    original.extend(tail)
    restored.extend(tail)
    assert restored.to_bytes() == original.to_bytes()


def test_deepcopy_memo_shares_repeated_references() -> None:
    sketch = _filled()
    copied = copy.deepcopy([sketch, sketch])
    assert copied[0] is copied[1]
    assert copied[0] is not sketch


@pytest.mark.parametrize("weight", [2**53 + 1, 2**60 + 3, 2**63 - 1])
def test_large_integer_weights_are_exact(weight: int) -> None:
    sketch = KLL(200, rng_seed=1)
    sketch.add(1.5, weight=weight)
    assert sketch.n == weight
    sketch.validate()
    assert KLL.from_bytes(sketch.to_bytes()).n == weight


def test_integer_weight_validation() -> None:
    sketch = KLL(200)
    for bad in (0, -1, -(2**70)):
        with pytest.raises(ValueError):
            sketch.add(1.0, weight=bad)
    with pytest.raises(OverflowError):
        sketch.add(1.0, weight=2**64)
    sketch.add(1.0, weight=True)
    sketch.add(1.0, weight=3.0)
    assert sketch.n == 4
