"""Exploratory paired date-block intervals for a completed volatility comparison.

Circular moving blocks preserve the observed date ordering. Each bootstrap draw
uses the same date indices for every horizon, model, and metric. Intervals are
descriptive percentile intervals, not IID tests, p-values, multiple-comparison
adjusted inference, or claims about future returns.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


MODELS = ("pred_persistence", "pred_price", "pred_full")
HORIZONS = (5, 20)
DEFAULT_BLOCK_LENGTHS = (20, 60)
DEFAULT_REPLICATES = 2000
DEFAULT_SEED = 20261201
VALUE_COLUMNS = ("log_mae", "rank_ic", "top_decile_expansion_rate", "universe_expansion_rate")


def prepare_metrics(frame):
    """Validate complete paired model/horizon rows and sort the full date axis."""
    required = {"date", "horizon", "model", "n", *VALUE_COLUMNS}
    if not required.issubset(frame.columns):
        raise ValueError(f"Missing daily metric columns: {sorted(required - set(frame.columns))}")
    data = frame[list(required)].copy()
    data["date"] = pd.to_datetime(data.date, errors="raise")
    if data.empty or data.date.isna().any():
        raise ValueError("Nonempty daily metrics with valid dates are required")
    if data.date.dt.tz is not None or not data.date.eq(data.date.dt.normalize()).all():
        raise ValueError("Dates must be timezone-free calendar dates without times")
    for column in ["horizon", "n", *VALUE_COLUMNS]:
        data[column] = pd.to_numeric(data[column], errors="raise")
    if set(data.horizon) != set(HORIZONS) or set(data.model) != set(MODELS):
        raise ValueError("Expected horizons 5/20 and persistence/price/full models")
    if data.duplicated(["date", "horizon", "model"]).any():
        raise ValueError("Duplicate date/horizon/model rows")
    if not data.groupby("date").size().eq(len(HORIZONS) * len(MODELS)).all():
        raise ValueError("Every date must contain every horizon/model pair")
    if not np.isfinite(data.n).all() or data.n.lt(2).any() or data.n.mod(1).ne(0).any():
        raise ValueError("Evaluation denominators n must be finite integer counts of at least two")
    if not data.groupby("date").n.nunique().eq(1).all():
        raise ValueError("Models and horizons must have a common evaluation denominator per date")
    if not np.isfinite(data.log_mae).all() or data.log_mae.lt(0).any():
        raise ValueError("All model/date log MAEs must be finite and nonnegative")
    if np.isinf(data[list(VALUE_COLUMNS)].to_numpy()).any():
        raise ValueError("Metrics must not contain infinite values; missing rank metrics may be NaN")
    if data.rank_ic.dropna().abs().gt(1 + 1e-12).any():
        raise ValueError("Rank IC must be in [-1, 1] when observed")
    for column in ("top_decile_expansion_rate", "universe_expansion_rate"):
        if not data[column].dropna().between(0, 1).all():
            raise ValueError(f"{column} must be in [0, 1] when observed")
    if not np.isfinite(data.universe_expansion_rate).all():
        raise ValueError("Universe expansion rates must be finite")
    # A common denominator alone cannot prove shared rows, but disagreement in
    # universe event rates demonstrates an inconsistent within-horizon cohort.
    for _, group in data.groupby(["date", "horizon"]):
        values = group.universe_expansion_rate.to_numpy()
        if not np.allclose(values, values[0], rtol=1e-12, atol=1e-12):
            raise ValueError("Within-horizon universe event rates differ across models")
    dates = pd.DatetimeIndex(sorted(data.date.unique()))
    panels = {
        horizon: data.loc[data.horizon.eq(horizon)].pivot(index="date", columns="model", values=list(VALUE_COLUMNS)).reindex(dates)
        for horizon in HORIZONS
    }
    return dates, panels


def circular_block_indices(n_dates, block_length, replicates, seed):
    """Draw complete circular blocks, retaining exactly n_dates per replicate."""
    if any(isinstance(value, bool) or not isinstance(value, (int, np.integer))
           for value in (n_dates, block_length, replicates, seed)):
        raise ValueError("Date counts, block length, replicates, and seed must be integers")
    if n_dates < 1 or block_length < 1 or replicates < 1 or seed < 0:
        raise ValueError("Positive date/block/replicate counts and nonnegative seed required")
    if block_length > n_dates:
        raise ValueError(f"Block length {block_length} exceeds the {n_dates} observed dates; no silent truncation")
    # Derive each block-length stream independently so CLI block ordering does
    # not change its draws. The same returned matrix serves all paired metrics.
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), int(block_length)]))
    n_blocks = (n_dates + block_length - 1) // block_length
    starts = rng.integers(0, n_dates, size=(replicates, n_blocks))
    indices = (starts[..., None] + np.arange(block_length)) % n_dates
    return indices.reshape(replicates, -1)[:, :n_dates]


def paired_statistic(left, right, indices, *, relative=False):
    """Full-minus-baseline difference, or 1-mean(full)/mean(baseline).

    Keep missing dates in the original axis. Both arrays are masked together
    only when evaluating a drawn statistic, never before generating blocks.
    """
    left, right = np.asarray(left, dtype=float), np.asarray(right, dtype=float)
    if left.ndim != 1 or left.shape != right.shape:
        raise ValueError("Paired inputs must have the same one-dimensional shape")
    valid = np.isfinite(left) & np.isfinite(right)
    paired_dates = int(valid.sum())
    drawn_valid = valid[indices]
    counts = drawn_valid.sum(axis=1)
    if relative:
        left_sum = np.where(valid, left, 0.)[indices].sum(axis=1)
        right_sum = np.where(valid, right, 0.)[indices].sum(axis=1)
        usable = (counts > 0) & (right_sum != 0)
        values = np.full(len(indices), np.nan)
        values[usable] = 1 - left_sum[usable] / right_sum[usable]
        baseline = right[valid].mean() if paired_dates else np.nan
        estimate = 1 - left[valid].mean() / baseline if paired_dates and baseline != 0 else np.nan
        zero_denominator = int(((counts > 0) & (right_sum == 0)).sum())
    else:
        difference = np.zeros_like(left)
        np.subtract(left, right, out=difference, where=valid)
        sums = difference[indices].sum(axis=1)
        values = np.full(len(indices), np.nan)
        np.divide(sums, counts, out=values, where=counts > 0)
        estimate = difference[valid].mean() if paired_dates else np.nan
        zero_denominator = 0
    finite = values[np.isfinite(values)]
    low, high = np.quantile(finite, [.025, .975], method="linear") if len(finite) else (np.nan, np.nan)
    convert = lambda value: float(value) if np.isfinite(value) else None
    return {
        "estimate": convert(estimate), "interval_2_5_percent": convert(low), "interval_97_5_percent": convert(high),
        "paired_finite_dates": paired_dates, "usable_replicates": len(finite),
        "empty_paired_replicates": int((counts == 0).sum()), "zero_denominator_replicates": zero_denominator,
        "minimum_paired_draw_count": int(counts.min()), "maximum_paired_draw_count": int(counts.max()),
        "interval_status": "available" if len(finite) else "unavailable_no_finite_bootstrap_statistics",
    }


def bootstrap(frame, block_lengths=DEFAULT_BLOCK_LENGTHS, replicates=DEFAULT_REPLICATES, seed=DEFAULT_SEED):
    dates, panels = prepare_metrics(frame)
    if not block_lengths or len(set(block_lengths)) != len(block_lengths):
        raise ValueError("Provide distinct positive block lengths")
    # Validate every requested length before calculating any partial result.
    for length in block_lengths:
        if isinstance(length, bool) or not isinstance(length, (int, np.integer)) or length < 1:
            raise ValueError("Block lengths must be positive integers")
        if length > len(dates):
            raise ValueError(f"Block length {length} exceeds the {len(dates)} observed dates; no silent truncation")
    specs = [
        ("full_minus_price_log_mae", "log_mae", "pred_price", False, "log units; negative means lower full-model error"),
        ("full_vs_price_log_mae_relative_reduction", "log_mae", "pred_price", True, "fraction; positive means lower full-model error"),
        ("full_minus_price_rank_ic", "rank_ic", "pred_price", False, "correlation difference; positive favors full"),
        ("full_minus_price_top_decile_expansion_rate", "top_decile_expansion_rate", "pred_price", False, "rate difference; multiply by 100 for percentage points"),
        ("full_vs_persistence_log_mae_relative_reduction", "log_mae", "pred_persistence", True, "fraction; positive means lower full-model error"),
    ]
    rows = []
    for length in block_lengths:
        indices = circular_block_indices(len(dates), length, replicates, seed)
        for horizon, panel in panels.items():
            for name, metric, baseline, relative, units in specs:
                result = paired_statistic(panel[(metric, "pred_full")], panel[(metric, baseline)], indices, relative=relative)
                rows.append({"block_length": int(length), "horizon": horizon, "metric": name, "units": units, **result})
    return {
        "status": "COMPLETE_EXPLORATORY_PAIRED_BLOCK_INTERVALS", "seed": int(seed),
        "block_lengths": [int(length) for length in block_lengths], "replicates_per_block_length": int(replicates),
        "date_count": len(dates), "first_date": str(dates.min().date()), "last_date": str(dates.max().date()),
        "method": "Circular moving-block bootstrap over the full sorted common date axis; identical indices across horizons and models",
        "stream_policy": "NumPy default_rng(SeedSequence([seed, block_length])); independent stream per block length",
        "block_policy": "Uniform starts, contiguous wraparound blocks; concatenate ceil(N/block_length) blocks and retain first N positions",
        "interval": "2.5th/97.5th percentiles with linear quantile interpolation over finite replicate statistics",
        "aggregation": "Equal weight per sampled date; relative MAE reduction is 1 - mean(full MAE)/mean(baseline MAE)",
        "missing_policy": "Never compress the date axis. Each metric uses paired finite values within sampled dates; empty or zero-denominator replicates are excluded and explicitly counted",
        "denominator_validation": "All horizon/model rows present; same n across all six rows per date; same universe rate within each horizon",
        "results": rows,
        "limitations": [
            "Exploratory intervals describe sensitivity to observed-period serial dependence; they do not guarantee future performance.",
            "Dates and securities are not claimed to be IID independent trials; no p-values are calculated.",
            "Circular wraparound treats the observed endpoints as adjacent when a sampled block crosses the boundary.",
            "Block choices 20 and 60 are sensitivity settings, not proven optimal dependence lengths.",
            "Intervals are unadjusted for comparisons across metrics, horizons, and block lengths.",
            "Daily aggregate inputs cannot re-establish identical security identities; equality relies on the upstream common-row comparison.",
            "Only dates are resampled; intervals condition on observed cross-sectional populations and do not resolve missing-label or data-vintage bias.",
            "Missing metric pairs can reduce effective dates; intervals with discarded replicates condition on a calculable statistic.",
            "No future-return significance, option profitability, or causal effect is established.",
        ],
    }


def run(comparison_dir, output, block_lengths=DEFAULT_BLOCK_LENGTHS, replicates=DEFAULT_REPLICATES, seed=DEFAULT_SEED):
    source = Path(comparison_dir) / "common_metrics_by_date.csv"
    target = Path(output)
    if source.resolve() == target.resolve():
        raise ValueError("Use an output distinct from the daily metrics source")
    frame = pd.read_csv(source)
    result = bootstrap(frame, block_lengths, replicates, seed)
    result["source"] = str(source.resolve())
    result["source_sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    temporary.replace(target)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--block-lengths", type=int, nargs="+", default=list(DEFAULT_BLOCK_LENGTHS))
    parser.add_argument("--replicates", type=int, default=DEFAULT_REPLICATES)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()
    result = run(**vars(args))
    print(json.dumps({"output": args.output, "date_count": result["date_count"],
                      "interval_rows": len(result["results"]), "replicates": result["replicates_per_block_length"]}))
