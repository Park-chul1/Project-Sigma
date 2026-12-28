from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd


_SUMMARY_CHUNK_SIZE = 131_072


def _summary_chunks(x: np.ndarray):
    # Buffer casts as well as reductions: np.asarray(..., dtype=float) would
    # otherwise allocate a second full tensor for float32 inputs. C-order also
    # handles strided/transposed arrays without flattening them into a copy.
    with np.nditer(
        x, flags=["external_loop", "buffered", "zerosize_ok", "refs_ok"],
        op_flags=["readonly"], op_dtypes=[np.float64], casting="unsafe",
        order="C", buffersize=_SUMMARY_CHUNK_SIZE,
    ) as iterator:
        yield from iterator


def _add_summary_sum(total: float, correction: float, subtotal: float) -> tuple[float, float]:
    """Compensate chunk accumulation without storing all partial sums."""
    updated = total + subtotal
    if np.isfinite(updated):
        if abs(total) >= abs(subtotal):
            correction += (total - updated) + subtotal
        else:
            correction += (subtotal - updated) + total
    else:
        # Preserve NumPy overflow/NaN behavior rather than compensating an
        # infinite result (which would turn a valid infinity into NaN).
        correction = 0.0
    return updated, correction


def array_summary(name: str, arr) -> dict:
    """Summarize an array with bounded working memory and float64 reductions.

    Match the original nanmean/nanstd contract: NaNs are omitted, infinities
    remain in the moments, and both moments are None when no finite value is
    present. The second pass computes population variance around the mean.
    """
    x = np.asarray(arr)
    finite_count = nan_count = posinf_count = neginf_count = 0
    total = correction = 0.0
    with np.errstate(over="ignore", invalid="ignore"):
        for chunk in _summary_chunks(x):
            finite = np.isfinite(chunk)
            finite_count += int(np.count_nonzero(finite))
            nan_count += int(np.count_nonzero(np.isnan(chunk)))
            posinf_count += int(np.count_nonzero(np.isposinf(chunk)))
            neginf_count += int(np.count_nonzero(np.isneginf(chunk)))
            subtotal = float(np.sum(chunk, where=finite, initial=0.0))
            total, correction = _add_summary_sum(total, correction, subtotal)

        mean = std = None
        if finite_count:
            if posinf_count or neginf_count:
                mean = float("nan") if posinf_count and neginf_count else float("inf") if posinf_count else -float("inf")
                std = float("nan")
            else:
                mean = (total + correction) / finite_count
                squared_sum = squared_correction = 0.0
                for chunk in _summary_chunks(x):
                    finite = np.isfinite(chunk)
                    squared = np.square(chunk - mean)
                    subtotal = float(np.sum(squared, where=finite, initial=0.0))
                    squared_sum, squared_correction = _add_summary_sum(squared_sum, squared_correction, subtotal)
                std = float(np.sqrt((squared_sum + squared_correction) / finite_count))

    return {
        "name": name,
        "shape": list(x.shape),
        "finite_ratio": finite_count / x.size if x.size else 0.0,
        "nan_count": nan_count,
        "posinf_count": posinf_count,
        "neginf_count": neginf_count,
        "mean": mean,
        "std": std,
    }


def factor_diagnostics(factors: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for name, df in factors.items():
        arr = df.to_numpy(dtype=float)
        fin = np.isfinite(arr)
        rows.append({
            "factor": name,
            "shape": str(list(arr.shape)),
            "finite_ratio": float(fin.mean()) if arr.size else 0.0,
            "mean": float(np.nanmean(arr)) if fin.any() else np.nan,
            "std": float(np.nanstd(arr)) if fin.any() else np.nan,
        })
    return pd.DataFrame(rows).sort_values("factor")


def save_json(obj: dict, path: str | Path) -> None:
    Path(path).write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")
