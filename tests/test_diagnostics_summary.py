from __future__ import annotations

import tracemalloc
import warnings

import numpy as np
import pytest

from factor_pipeline.diagnostics import array_summary


def reference_summary(name, arr):
    x = np.asarray(arr, dtype=float)
    finite = np.isfinite(x)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return {
            "name": name,
            "shape": list(x.shape),
            "finite_ratio": float(finite.mean()) if x.size else 0.0,
            "nan_count": int(np.isnan(x).sum()),
            "posinf_count": int(np.isposinf(x).sum()),
            "neginf_count": int(np.isneginf(x).sum()),
            "mean": float(np.nanmean(x)) if finite.any() else None,
            "std": float(np.nanstd(x)) if finite.any() else None,
        }


def assert_summary_matches(arr):
    actual = array_summary("sample", arr)
    expected = reference_summary("sample", arr)
    assert actual.keys() == expected.keys()
    for key in expected:
        if key in {"mean", "std"} and expected[key] is not None:
            np.testing.assert_allclose(actual[key], expected[key], rtol=1e-12, atol=1e-12, equal_nan=True)
        else:
            assert actual[key] == expected[key]


@pytest.mark.parametrize("arr", [
    np.empty((0, 2, 3)),
    np.array(7.5),
    np.array([np.nan, np.nan]),
    np.array([np.inf, -np.inf, np.nan]),
    np.array([1.0, np.nan, np.inf]),
    np.array([1.0, np.nan, -np.inf]),
    np.array([1.0, np.nan, np.inf, -np.inf]),
    np.arange(60).reshape(3, 4, 5),
    [[1, 2], [3, 4]],
    np.array(["1", "2", "nan"], dtype=object),
])
def test_array_summary_preserves_shape_counts_and_nonfinite_semantics(arr):
    assert_summary_matches(arr)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("layout", ["contiguous", "transposed", "strided"])
def test_array_summary_matches_numpy_across_chunks_and_memory_layouts(dtype, layout):
    arr = np.random.default_rng(1234).normal(size=(121, 117, 23)).astype(dtype)
    arr[::7, ::5, ::3] = np.nan
    if layout == "transposed":
        arr = arr.transpose(2, 0, 1)
    elif layout == "strided":
        arr = arr[::-1, ::2, ::-1]
    assert_summary_matches(arr)


def test_array_summary_stable_for_small_variance_around_large_mean():
    arr = 1e8 + np.random.default_rng(4321).normal(scale=0.01, size=400_001)
    arr[::100] = np.nan
    assert_summary_matches(arr)


def test_array_summary_does_not_allocate_tensor_sized_float64_or_mask_copies():
    # A full float64 cast alone would need 32 MB. All summary working buffers
    # together remain below 8 MB even for a noncontiguous float32 tensor.
    arr = np.ones((2_000, 2_000), dtype=np.float32).T
    arr[0, 0] = np.nan
    tracemalloc.start()
    try:
        result = array_summary("large", arr)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert result["mean"] == 1.0 and result["std"] == 0.0
    assert result["nan_count"] == 1
    assert peak < 8_000_000
