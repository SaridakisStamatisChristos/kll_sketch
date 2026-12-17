"""Regression tests for the 3.2.4 input-validation and validate() fixes.

They run against whichever backend is active, so CI covers both the
pure-Python job and the native job.
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from kll_sketch import KLL

TEXT_VALUES = ["3.5", "nan", "inf", "1e9", b"2.0", bytearray(b"2.0"), ""]


def _filled() -> KLL:
    sketch = KLL(200, rng_seed=1)
    sketch.extend([float(i) for i in range(1_000)])
    return sketch


@pytest.mark.parametrize("value", TEXT_VALUES)
def test_add_rejects_text(value) -> None:
    sketch = KLL(200, rng_seed=1)
    with pytest.raises(TypeError):
        sketch.add(value)
    assert sketch.n == 0


@pytest.mark.parametrize("container", [list, tuple, iter])
def test_extend_rejects_text_like_other_invalid_values(container) -> None:
    # Text must behave exactly like any other invalid element: the valid
    # prefix is ingested, then TypeError, identically on both backends.
    sketch = KLL(200, rng_seed=1)
    with pytest.raises(TypeError):
        sketch.extend(container([1.0] * 100 + ["2.0"] + [3.0] * 100))
    assert sketch.n == 100
    sketch.validate()

    reference = KLL(200, rng_seed=1)
    with pytest.raises(TypeError):
        reference.extend(container([1.0] * 100 + [object()] + [3.0] * 100))
    assert sketch.to_bytes() == reference.to_bytes()


def test_queries_reject_text() -> None:
    sketch = _filled()
    with pytest.raises(TypeError):
        sketch.quantile("0.5")
    with pytest.raises(TypeError):
        sketch.quantiles_at([0.1, "0.5"])
    with pytest.raises(TypeError):
        sketch.rank("10")
    with pytest.raises(TypeError):
        sketch.ranks([1.0, "10"])
    with pytest.raises(TypeError):
        sketch.cdf(["10"])
    with pytest.raises(TypeError):
        sketch.pmf([1.0, "10"])


def test_weight_rejects_text() -> None:
    sketch = KLL(200, rng_seed=1)
    with pytest.raises(TypeError):
        sketch.add(1.0, weight="3")
    with pytest.raises(TypeError):
        sketch.add(1.0, weight=b"3")
    assert sketch.n == 0


def test_numeric_inputs_still_accepted() -> None:
    from decimal import Decimal
    from fractions import Fraction

    sketch = KLL(200, rng_seed=1)
    sketch.extend([1, 2.5, True, Decimal("3.25"), Fraction(7, 2)])
    assert sketch.n == 5
    assert sketch.min_value == 1.0
    assert sketch.max_value == 3.5


def test_validate_detects_corruption() -> None:
    sketch = _filled()
    sketch.validate()
    sketch._n += 1
    with pytest.raises(AssertionError, match="represented mass"):
        sketch.validate()


def test_validate_runs_under_optimize_flag() -> None:
    # Under `python -O` bare assert statements are stripped; validate() must
    # still detect a corrupted sketch.
    import kll_sketch

    root = str(Path(kll_sketch.__file__).resolve().parents[1])
    script = textwrap.dedent(
        f"""
        import sys
        sys.path.insert(0, {root!r})
        from kll_sketch import KLL
        assert False, "asserts are active"
        """
    )
    probe = subprocess.run([sys.executable, "-O", "-c", script], capture_output=True)
    assert probe.returncode == 0, "interpreter did not strip asserts under -O"

    script = textwrap.dedent(
        f"""
        import sys
        sys.path.insert(0, {root!r})
        from kll_sketch import KLL
        sketch = KLL(200, rng_seed=1)
        sketch.extend([float(i) for i in range(1000)])
        sketch._n += 1
        try:
            sketch.validate()
        except AssertionError:
            print("detected")
        else:
            print("missed")
        """
    )
    # The invariant checks live in the Python implementation; with the native
    # backend validate() first re-syncs from native state, which would undo
    # the deliberate corruption below.
    env = {**os.environ, "KLL_SKETCH_DISABLE_NATIVE": "1"}
    result = subprocess.run(
        [sys.executable, "-O", "-c", script], capture_output=True, text=True, env=env
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "detected"
