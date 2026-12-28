"""Read-only, per-date diagnostics of stored realized factor-return regressions.

These are in-sample fitted returns using the realized forward return that
estimated each coefficient vector. They are not forecasts or trading results.
The exposure tensor is memory mapped and inspected one date at a time.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
import pandas as pd


def one_date_fit(X: np.ndarray, returns: np.ndarray, coefficients: np.ndarray,
                 tradable: np.ndarray) -> dict:
    """Use the same observations, exposure filling and y centering as estimation."""
    mask = np.isfinite(returns) & np.any(np.isfinite(X), axis=1) & tradable.astype(bool)
    count = int(mask.sum())
    result = {"n_observations": count, "fitted": bool(count and np.isfinite(coefficients).all()),
              "n_factors": int(len(coefficients))}
    if not result["fitted"]:
        return result
    exposures = X[mask]
    exposures = np.where(np.isfinite(exposures), exposures, 0.0)
    raw_returns = returns[mask]
    raw_mean = float(raw_returns.mean())
    centered_returns = raw_returns - raw_mean
    fitted = exposures @ coefficients
    residual = centered_returns - fitted
    sse = float(residual @ residual)
    sst = float(centered_returns @ centered_returns)
    residual_mean = float(residual.mean())
    residual_std = float(residual.std(ddof=0))
    return_variance = float(centered_returns.var(ddof=0))
    quantiles = np.quantile(residual, [0.01, 0.05, 0.5, 0.95, 0.99])
    result.update({
        "mean_return": raw_mean,
        "return_std": float(np.sqrt(return_variance)),
        "fitted_mean": float(fitted.mean()),
        "fitted_std": float(fitted.std(ddof=0)),
        "centered_R2": 1.0 - sse / sst if sst > 0 else np.nan,
        "explained_variance": 1.0 - residual_std ** 2 / return_variance if return_variance > 0 else np.nan,
        "residual_rmse": float(np.sqrt(sse / count)),
        "residual_mae": float(np.abs(residual).mean()),
        "residual_mean": residual_mean,
        "residual_std": residual_std,
        "residual_min": float(residual.min()),
        "residual_p01": float(quantiles[0]),
        "residual_p05": float(quantiles[1]),
        "residual_median": float(quantiles[2]),
        "residual_p95": float(quantiles[3]),
        "residual_p99": float(quantiles[4]),
        "residual_max": float(residual.max()),
        "residual_sum": float(residual.sum()),
        "absolute_residual_sum": float(np.abs(residual).sum()),
        "residual_sum_squares": sse,
        "centered_return_sum_squares": sst,
        "coefficient_l2_norm": float(np.linalg.norm(coefficients)),
    })
    return result


def summarize_window(daily: pd.DataFrame, start: str, end: str) -> dict:
    dates = pd.to_datetime(daily["date"])
    selected = daily.loc[dates.between(start, end)]
    fitted = selected.loc[selected["fitted"]].copy()
    result = {"start": start, "end": end, "observed_dates": len(selected),
              "fitted_dates": len(fitted), "unfitted_dates": int((~selected["fitted"]).sum()),
              "observations_on_fitted_dates": int(fitted["n_observations"].sum())}
    if fitted.empty:
        return result
    count = result["observations_on_fitted_dates"]
    sse = float(fitted["residual_sum_squares"].sum())
    sst = float(fitted["centered_return_sum_squares"].sum())
    residual_mean = float(fitted["residual_sum"].sum() / count)
    result.update({
        "first_fitted_date": str(fitted["date"].iloc[0]),
        "last_fitted_date": str(fitted["date"].iloc[-1]),
        "mean_daily_observations": float(fitted["n_observations"].mean()),
        "min_daily_observations": int(fitted["n_observations"].min()),
        "max_daily_observations": int(fitted["n_observations"].max()),
        "mean_daily_centered_R2": float(fitted["centered_R2"].mean()),
        "median_daily_centered_R2": float(fitted["centered_R2"].median()),
        "daily_centered_R2_p10": float(fitted["centered_R2"].quantile(0.1)),
        "daily_centered_R2_p90": float(fitted["centered_R2"].quantile(0.9)),
        "pooled_centered_R2": 1.0 - sse / sst if sst > 0 else np.nan,
        "mean_daily_explained_variance": float(fitted["explained_variance"].mean()),
        "pooled_residual_rmse": float(np.sqrt(sse / count)),
        "mean_daily_residual_rmse": float(fitted["residual_rmse"].mean()),
        "pooled_residual_mae": float(fitted["absolute_residual_sum"].sum() / count),
        "pooled_residual_mean": residual_mean,
        "pooled_residual_std": float(np.sqrt(max(0.0, sse / count - residual_mean ** 2))),
        "residual_min": float(fitted["residual_min"].min()),
        "residual_max": float(fitted["residual_max"].max()),
        "residual_sum_squares": sse,
        "centered_return_sum_squares": sst,
    })
    return result


def _json_safe(value):
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def run(data_dir: Path, output_dir: Path) -> dict:
    X = np.load(data_dir / "X.npy", mmap_mode="r", allow_pickle=False)
    returns = np.load(data_dir / "r.npy", mmap_mode="r", allow_pickle=False)
    coefficients = np.load(data_dir / "factor_returns.npy", mmap_mode="r", allow_pickle=False)
    tradable = np.load(data_dir / "tradable_mask.npy", mmap_mode="r", allow_pickle=False)
    dates = pd.to_datetime(pd.read_csv(data_dir / "dates.csv")["date"])
    if X.ndim != 3 or returns.shape != X.shape[:2] or tradable.shape != X.shape[:2] or coefficients.shape != (X.shape[0], X.shape[2]) or len(dates) != X.shape[0]:
        raise ValueError("Saved regression arrays and date labels have inconsistent dimensions")
    pipeline = json.loads((data_dir / "pipeline_summary.json").read_text())
    horizon = int(pipeline["params"]["horizon"])
    ridge = pd.read_csv(data_dir / "ridge_diagnostics.csv")
    if len(ridge) != len(dates) or not pd.to_datetime(ridge["date"]).equals(dates):
        raise ValueError("Saved ridge diagnostics do not match the model date labels")
    rows = []
    for t, date in enumerate(dates):
        row = {"date": date.date().isoformat(),
               "return_date": dates.iloc[t + horizon].date().isoformat() if t + horizon < len(dates) else None,
               "selected_ridge": float(ridge["selected_ridge"].iloc[t])}
        row.update(one_date_fit(X[t], returns[t], coefficients[t], tradable[t]))
        if row["n_observations"] != int(ridge["n_observations"].iloc[t]):
            raise ValueError(f"Observation mask differs from saved estimation on {row['date']}")
        rows.append(row)
    daily = pd.DataFrame(rows)
    summary = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_directory": str(data_dir),
        "source_build_utc": pipeline.get("built_at_utc"),
        "interpretation": "In-sample fitted cross-sectional returns: stored factor coefficients were estimated using these realized forward returns. These metrics are not forecasts, out-of-sample validation, or portfolio performance.",
        "previous_model_regression_metrics": "Unavailable: previous X, return and factor-coefficient histories were not retained; no previous regression metrics are inferred.",
        "definitions": {
            "observations": "finite forward return, at least one finite exposure, and true tradable mask, exactly as in estimation",
            "centered_target": "realized forward return minus its mean across selected securities on the same signal date",
            "fitted_return": "X[t] @ factor_returns[t], replacing any remaining nonfinite selected exposures with zero",
            "centered_R2": "1 - sum((centered_target - fitted_return)^2) / sum(centered_target^2)",
            "explained_variance": "1 - population_variance(residual) / population_variance(centered_target)",
            "pooled_centered_R2": "1 - sum(daily residual sum of squares) / sum(daily centered-target sum of squares)",
            "residual_units": "decimal return; 0.01 means one percentage point",
            "window_assignment": "signal-date window; return_date identifies the forward outcome date",
        },
        "shape": list(X.shape),
        "factor_count": int(X.shape[2]),
        "forward_horizon_sessions": horizon,
        "observation_counts_match_saved_ridge_diagnostics": True,
        "windows": {
            "2023_2025": summarize_window(daily, "2023-01-01", "2025-12-31"),
            "2024_2025": summarize_window(daily, "2024-01-01", "2025-12-31"),
        },
        "by_year": {str(year): summarize_window(daily, f"{year}-01-01", f"{year}-12-31")
                    for year in sorted(dates.dt.year.unique().tolist())},
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    daily.to_csv(output_dir / "new_regression_fit.csv", index=False)
    safe = _json_safe(summary)
    (output_dir / "new_regression_summary.json").write_text(json.dumps(safe, indent=2, allow_nan=False) + "\n")
    return safe


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed_crsp"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/comparison_previous_vs_crsp"))
    args = parser.parse_args()
    summary = run(args.data_dir, args.output_dir)
    print(json.dumps(summary["windows"], indent=2))


if __name__ == "__main__":
    main()
