"""Offline one-session heteroskedasticity research on saved factor arrays."""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from factor_pipeline.residual_scale import (
    StudentT, calibrate_t, fit_scaled_ridge, lagged_scales, reference_fit,
)


@dataclass
class Panel:
    dates: pd.DatetimeIndex
    names: list[str]
    x: np.ndarray
    r: np.ndarray
    valid: np.ndarray
    keep: np.ndarray

    def section(self, i):
        ids = np.flatnonzero(self.valid[i])
        a = self.x[i][np.ix_(ids, self.keep)]
        return ids, np.where(np.isfinite(a), a, 0.), self.r[i, ids]


def load_panel(root, drop_factor=None):
    root = Path(root)
    info = json.loads((root / "pipeline_summary.json").read_text())
    if info.get("params", {}).get("horizon") != 1:
        raise ValueError("Only a verified one-session horizon is supported")
    dates = pd.DatetimeIndex(pd.to_datetime(pd.read_csv(root / "dates.csv")["date"]))
    names = pd.read_csv(root / "factor_names.csv")["factor"].tolist()
    if len(dates) < 3 or dates.hasnans or dates.has_duplicates or not dates.is_monotonic_increasing:
        raise ValueError("Expected strictly increasing dates")
    if not names or not all(isinstance(n, str) and n for n in names) or len(set(names)) != len(names):
        raise ValueError("Expected unique factor names")
    if drop_factor is not None and (drop_factor not in names or len(names) == 1):
        raise ValueError("Cannot remove requested factor")
    keep = np.array([i for i, name in enumerate(names) if name != drop_factor])

    def load(key):
        return np.load(root / f"{key}.npy", mmap_mode="r", allow_pickle=False)

    x, r = load("X"), load("r")
    if r.ndim != 2 or len(r) != len(dates) or x.shape != (*r.shape, len(names)):
        raise ValueError("Misaligned factor/return panel")
    if r.shape[1] < 25:
        raise ValueError("Need at least five held-out names to form quintiles")
    valid = np.isfinite(r)
    masks = ["tradable_mask", "terminal_return_mask"]
    if (root / "training_mask.npy").exists():
        masks.append("training_mask")
    for key in masks:
        mask = load(key)
        if mask.shape != r.shape or mask.dtype != np.bool_:
            raise ValueError(f"Expected aligned boolean {key}")
        valid &= ~mask if key == "terminal_return_mask" else mask
    valid[-1] = False
    for i in range(len(dates) - 1):
        valid[i] &= np.isfinite(x[i][:, keep]).any(axis=1)
    return Panel(dates, [names[k] for k in keep], x, r, valid, keep)


def reference_errors(panel, held, ridge, min_names):
    """Past held-name errors may inform that name's scale, never a training fit."""
    z = np.full(panel.r.shape, np.nan)
    for i in range(len(panel.dates) - 1):
        ids, a, y = panel.section(i)
        train = ~held[ids]
        if train.sum() < min_names:
            continue
        mu, b, width = reference_fit(a[train], y[train], ridge)
        z[i, ids] = (y - mu - a @ b) / width
    return z


def density_scores(z, scales, held, cutoff):
    """Freeze shapes before validation. Score both densities in common units."""
    errors = z[:, held]
    rel = scales[:, held]
    train, test = np.isfinite(errors), np.isfinite(errors)
    train[cutoff:] = False
    test[:cutoff] = False
    if not train.any() or not test.any():
        raise ValueError("Both calibration and validation need usable held-out observations")
    results = {}
    densities = []
    for label, scale in (("common", np.ones_like(rel)), ("per_stock", rel)):
        t = calibrate_t(errors[train] / scale[train])
        nll = t.nll(errors[test] / scale[test]) + np.log(scale[test])
        results[label] = {**asdict(t), "mean_nll": float(nll.mean())}
        densities.append(t)
    results.update(n_calibration=int(train.sum()), n_validation=int(test.sum()))
    return densities, results


def validate(panel, held, z, scales, cold, cutoff, ridge, densities):
    common, adjusted = densities
    rows, buckets, histories = [], [], []
    for i in range(cutoff, len(panel.dates) - 1):
        ids, a, y = panel.section(i)
        test = held[ids]
        if not test.any() or not np.isfinite(z[i, ids]).all():
            continue
        x, target = a[~test], y[~test]
        mu, reference, width = reference_fit(x, target, ridge)
        scale = scales[i, ids]
        relative = scale[~test]
        # Compare the same realized errors before and after standardization.
        # Break ties deterministically, assigning equal numbers to each group.
        order = np.argsort(scale[test], kind="stable")
        raw = z[i, ids[test]]
        is_new = cold[i, ids[test]]
        for label, idx in (("short", is_new), ("established", ~is_new)):
            if idx.any():
                value = raw[idx] / scale[test][idx]
                histories.append((label, idx.sum(), raw[idx] @ raw[idx], value @ value))
        if len(order) >= 5:
            for group, idx in enumerate(np.array_split(order, 5), 1):
                scaled = raw[idx] / scale[test][idx]
                buckets.append((group, idx.size, raw[idx] @ raw[idx], scaled @ scaled))
        variants = [
            ("gaussian", None, None),
            ("weighted_gaussian", relative, None),
            ("student", np.ones_like(relative), common),
            ("weighted_student_fixed", relative, common),
            ("weighted_student_refit", relative, adjusted),
        ]
        for name, rel, t in variants:
            beta, steps = (reference, 1) if rel is None else fit_scaled_ridge(
                x, target - mu, rel, ridge, student=t, reference_width=width)
            e = y[test] - mu - a[test] @ beta
            rows.append(dict(return_date=panel.dates[i + 1].date(), model=name, n=len(e),
                             sae=np.abs(e).sum(), sse=e @ e, iterations=steps))
    if not buckets:
        raise ValueError("No validation date has enough held-out names for quintiles")
    daily = pd.DataFrame(rows)
    agg = daily.groupby("model", sort=False).agg(
        days=("n", "size"), n=("n", "sum"), sae=("sae", "sum"), sse=("sse", "sum"),
        max_iterations=("iterations", "max"))
    agg["mae_bp"] = 1e4 * agg.pop("sae") / agg.n
    agg["rmse_bp"] = 1e4 * np.sqrt(agg.pop("sse") / agg.n)

    def rms_groups(records, label):
        groups = pd.DataFrame(records, columns=[label, "n", "raw", "scaled"]).groupby(label).sum()
        for col in ("raw", "scaled"):
            groups[col] = np.sqrt(groups[col] / groups.n)
        return groups

    return daily, agg, rms_groups(buckets, "quintile"), rms_groups(histories, "history")


def refit(panel, cutoff, ridge, distribution, window, min_history, min_names, pool):
    """Full-universe refit for research, separate from held-out evaluation."""
    z = reference_errors(panel, np.zeros(panel.r.shape[1], dtype=bool), ridge, min_names)
    training = np.ones(panel.r.shape[1], dtype=bool) if pool else None
    scales, _ = lagged_scales(z, window, min_history, training_names=training)
    f = np.full((len(panel.dates), len(panel.names)), np.nan)
    sensitivity = []
    for i in range(cutoff, len(panel.dates) - 1):
        ids, x, y = panel.section(i)
        if len(y) < min_names:
            continue
        mu, _, width = reference_fit(x, y, ridge)
        kwargs = dict(relative=scales[i, ids], ridge=ridge, student=distribution, reference_width=width)
        f[i], steps = fit_scaled_ridge(x, y - mu, **kwargs)
        clipped = np.clip(y, *np.quantile(y, [.005, .995]))
        alt, _ = fit_scaled_ridge(x, clipped - clipped.mean(), **kwargs)
        diff = f[i] - alt
        sensitivity.append(dict(exposure_date=panel.dates[i].date(), return_date=panel.dates[i + 1].date(),
                                iterations=steps, n=len(y), coef_rms_bp=1e4*np.sqrt(np.mean(diff**2)),
                                stock_rms_bp=1e4*np.sqrt(np.mean((x @ diff)**2))))
    return f, pd.DataFrame(sensitivity)


def run(input_dir, output_dir, test_start="2025-01-01", drop_factor=None, window=60,
        min_history=20, ridge=1e-4, min_names=30, seed=42, pool_short_history=False):
    out = Path(output_dir)
    if out.exists():
        raise FileExistsError("Select a new output directory, separate from the input")
    if not np.isfinite(ridge) or ridge <= 0 or min_names < 2:
        raise ValueError("Need positive ridge and min_names >= 2")
    panel = load_panel(input_dir, drop_factor)
    # Split on realization dates, not exposure dates.
    cutoff = int(panel.dates[1:].searchsorted(pd.Timestamp(test_start)))
    if cutoff <= 0 or cutoff >= len(panel.dates) - 1:
        raise ValueError("test_start must split the return dates")
    held = np.zeros(panel.r.shape[1], dtype=bool)
    held[np.random.default_rng(seed).permutation(len(held))[:len(held) // 5]] = True
    if not 1 <= min_history <= window:
        raise ValueError("Need 1 <= min_history <= window")
    z = reference_errors(panel, held, ridge, min_names)
    training = ~held if pool_short_history else None
    scales, cold = lagged_scales(z, window, min_history, training_names=training)
    densities, density = density_scores(z, scales, held, cutoff)
    daily, scores, groups, history = validate(panel, held, z, scales, cold, cutoff, ridge, densities)
    f, sensitivity = refit(panel, cutoff, ridge, densities[1], window, min_history, min_names,
                           pool_short_history)
    metrics = groups[["raw", "scaled"]]
    if (metrics <= 0).any().any():
        raise ValueError("Zero RMS in a risk bucket, cannot report ratios")
    summary = dict(factors=len(panel.names), dropped=drop_factor, ridge=ridge, window=window,
                   min_history=min_history, min_names=min_names, seed=seed, density=density,
                   pool_short_history=pool_short_history, history=history.to_dict("index"),
                   first_validation_return=str(daily.return_date.min()),
                   last_return=str(daily.return_date.max()), validation=scores.to_dict("index"),
                   high_low_rms_ratio=(metrics.loc[5] / metrics.loc[1]).to_dict(),
                   max_min_rms_ratio=(metrics.max() / metrics.min()).to_dict(),
                   coef_median_bp=float(sensitivity.coef_rms_bp.median()),
                   stock_median_bp=float(sensitivity.stock_rms_bp.median()))
    serialized = json.dumps(summary, indent=2, allow_nan=False)
    out.mkdir(parents=True)
    daily.to_csv(out / "daily.csv", index=False)
    scores.to_csv(out / "validation.csv")
    groups.to_csv(out / "quintiles.csv")
    history.to_csv(out / "history.csv")
    sensitivity.to_csv(out / "sensitivity.csv", index=False)
    np.save(out / "factor_returns.npy", f)
    pd.DataFrame({"factor": panel.names}).to_csv(out / "factor_names.csv", index=False)
    frame = pd.DataFrame(f, columns=panel.names)
    frame.insert(0, "return_date", pd.Series(panel.dates).shift(-1))
    frame.insert(0, "exposure_date", panel.dates)
    frame.to_csv(out / "factor_returns.csv", index=False)
    (out / "summary.json").write_text(serialized + "\n")
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input-dir", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--test-start", default="2025-01-01")
    p.add_argument("--drop-factor")
    p.add_argument("--pool-short-history", action="store_true",
                   help="Use a lagged training-cohort scale for names without enough history")
    p.add_argument("--window", type=int, default=60)
    p.add_argument("--min-history", type=int, default=20)
    p.add_argument("--min-names", type=int, default=30)
    p.add_argument("--ridge", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=42)
    print(json.dumps(run(**vars(p.parse_args())), indent=2))
