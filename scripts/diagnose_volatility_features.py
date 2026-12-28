"""Rebuild only the last H20 training slice for bounded-memory diagnostics.

This is not a new walk-forward experiment or feature selection. All historical
sessions are retained when building rolling features, but only the original
H-session training grid is materialized. The final single fit is checked against
the saved coefficients before feature correlations are reported.
"""
from __future__ import annotations

import argparse
import gc
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.run_volatility_research import _read_price_panels, _add_batched_factors
from factor_pipeline.panel import build_tradable_mask, delisting_dates
from factor_pipeline.universe import build_nasdaq_membership_mask, exclude_bottom_market_cap
from factor_pipeline.price_volume_factors import build_price_volume_factors
from factor_pipeline.fundamental_factors import fundamentals_to_daily, build_fundamental_factors
from factor_pipeline.volatility_research import volatility_targets, LogExpansionRidge


def run(input_dir, research_dir, output_dir, batch_size=128):
    started = time.monotonic()
    def progress(message):
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
        print(f"[{time.monotonic()-started:.1f}s peak={peak:.1f}MiB] {message}", flush=True)

    root, research, out = map(Path, (input_dir, research_dir, output_dir))
    out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((research / "experiment_manifest.json").read_text())
    horizon, lookback = manifest["horizon"], manifest["lookback"]
    cutoff = pd.Timestamp(manifest["latest_fit_cutoff"])
    features = manifest["input_features"]
    metadata = pd.read_csv(root / "tickers.csv", dtype={"ticker": str})
    tickers = metadata.ticker.tolist()
    dates = pd.DatetimeIndex(pd.to_datetime(pd.read_csv(root / "dates.csv").date))
    progress("reading projected price panels")
    panel = _read_price_panels(root / "daily_bars.parquet", dates, tickers)
    membership = pd.read_parquet(root / "nasdaq_membership.parquet")
    members = build_nasdaq_membership_mask(membership, dates, tickers)
    eligible = build_tradable_mask(panel) & exclude_bottom_market_cap(panel["market_cap"], members)
    del members, membership
    for security, event in delisting_dates(metadata, tickers).dropna().items():
        eligible.loc[dates >= event, security] = False
        panel["adj_close"].loc[dates >= event, security] = np.nan
    grid = np.array([i for i in range(0, len(dates)-horizon, horizon)
                     if dates[i+horizon] < cutoff], dtype=int)
    grid_mask = eligible.iloc[grid].to_numpy(dtype=bool)
    gi, ni = np.where(grid_mask)
    ti = grid[gi]
    train = pd.DataFrame({"date": dates.to_numpy()[ti],
                          "security": np.asarray(tickers)[ni], "session": ti,
                          "label_end": dates.to_numpy()[ti+horizon]})
    label_arrays = {name: np.full(len(train), np.nan)
                    for name in ("rv_past", "rv_future", "log_expansion", "expansion_ratio")}
    market_past = np.full(grid_mask.shape, np.nan)
    progress(f"rebuilding exact labels on {len(grid)} training-grid dates")
    for start in range(0, len(tickers), batch_size):
        stop = min(start+batch_size, len(tickers))
        labels = volatility_targets(panel["adj_close"].iloc[:, start:stop], horizon, lookback)
        positions = np.flatnonzero((ni >= start) & (ni < stop))
        for name, values in labels.items():
            selected = values.to_numpy()[ti[positions], ni[positions]-start]
            selected[~np.isfinite(selected)] = np.nan
            label_arrays[name][positions] = selected
        market_past[:, start:stop] = labels["rv_past"].iloc[grid].where(grid_mask[:, start:stop]).to_numpy()
    del labels, selected, positions, eligible
    market = pd.Series(pd.DataFrame(market_past).median(axis=1).to_numpy(), index=dates[grid])
    del market_past, grid_mask
    for name in list(label_arrays):
        train[name] = label_arrays.pop(name)
    valid = np.isfinite(train.log_expansion).to_numpy()
    train = train.loc[valid].reset_index(drop=True)
    ti, ni = ti[valid], ni[valid]
    train["x__log_rv_past"] = np.log(train.rv_past.clip(lower=.01))
    train["x__market_median_rv"] = train.date.map(market)
    del gi, market, valid
    gc.collect()
    progress(f"rebuilding price features for {len(train):,} training rows")
    def price_batch(start, stop):
        return build_price_volume_factors({name: panel[name].iloc[:, start:stop]
                                          for name in ("adj_close", "open", "high", "low", "volume")})
    _add_batched_factors(train, ti, ni, len(tickers), batch_size, price_batch)
    del price_batch
    panel = {name: panel[name] for name in ("raw_close", "market_cap")}
    gc.collect()
    financials = pd.read_parquet(root / "financials_ttm.parquet")
    financials["ticker"] = financials.ticker.astype(str)
    financials["available_date"] = pd.to_datetime(financials.available_date) + pd.Timedelta(days=1)
    needed = {"ticker", "available_date", "assets", "current_assets", "current_liabilities",
              "equity", "debt", "cash", "revenues", "gross_profit", "operating_income",
              "net_income", "operating_cash_flow", "free_cash_flow", "shares_basic", "shares_diluted"}
    financials = financials[[c for c in financials if c in needed]]
    progress("rebuilding financial features")
    def fundamental_batch(start, stop):
        batch_tickers = tickers[start:stop]
        daily = fundamentals_to_daily(financials.loc[financials.ticker.isin(batch_tickers)], dates, batch_tickers)
        return build_fundamental_factors(daily, panel["raw_close"].iloc[:, start:stop],
                                        panel["market_cap"].iloc[:, start:stop])
    _add_batched_factors(train, ti, ni, len(tickers), batch_size, fundamental_batch)
    del fundamental_batch, financials, panel, ti, ni
    gc.collect()
    progress("checking last fitted model against saved coefficients")
    model = LogExpansionRidge(manifest["alpha"], manifest["min_coverage"]).fit(train, features)
    names = model.features + [f+"__missing" for f in model.features]
    saved = pd.read_csv(research / "latest_coefficients.csv").set_index("feature").coefficient
    difference = float(np.max(np.abs(model.coef-saved.reindex(names).to_numpy())))
    if names != saved.index.tolist() or difference >= 1e-12:
        raise ValueError(f"Reconstructed training model differs from saved coefficients: {difference}")
    n, width = len(train), len(names)
    total, gram = np.zeros(width), np.zeros((width, width))
    for start in range(0, n, 25000):
        z = model.transform(train.iloc[start:start+25000])
        total += z.sum(axis=0)
        gram += z.T @ z
    gram -= np.outer(total, total) / n
    norms = np.sqrt(np.maximum(np.diag(gram), 0))
    active = norms > 1e-10
    corr = np.full((width, width), np.nan)
    corr[np.ix_(active, active)] = gram[np.ix_(active, active)] / np.outer(norms[active], norms[active])
    raw_width = len(model.features)
    raw_corr = corr[:raw_width, :raw_width]
    raw_vif = np.diag(np.linalg.inv(raw_corr))
    actual_design_vif = []
    active_positions = np.flatnonzero(active)
    for j in range(raw_width):
        others = active_positions[active_positions != j]
        rr = corr[np.ix_(others, others)]
        r = corr[j, others]
        residual = 1-float(r @ np.linalg.pinv(rr, rcond=1e-12) @ r)
        actual_design_vif.append(float(1/residual) if residual > 1e-10 else None)
    coef_table = pd.DataFrame({"feature": model.features,
                              "standardized_coefficient": model.coef[:raw_width],
                              "absolute_coefficient": np.abs(model.coef[:raw_width]),
                              "vif_47_numeric_features": raw_vif,
                              "vif_conditioning_on_missing_indicators": actual_design_vif,
                              "centered_transformed_l2_norm": norms[:raw_width],
                              "training_observed_fraction": [float(train[f].notna().mean()) for f in model.features]})
    coef_table.sort_values("absolute_coefficient", ascending=False).to_csv(out / "feature_coefficients_vif.csv", index=False)
    pd.DataFrame(raw_corr, index=model.features, columns=model.features).to_csv(out / "feature_correlation_matrix.csv")
    pairs = [{"feature_a": model.features[i], "feature_b": model.features[j],
              "correlation": float(raw_corr[i,j]), "absolute_correlation": float(abs(raw_corr[i,j]))}
             for i in range(raw_width) for j in range(i+1,raw_width)]
    pairs = sorted(pairs, key=lambda p: p["absolute_correlation"], reverse=True)
    pd.DataFrame(pairs).to_csv(out / "feature_correlation_pairs.csv", index=False)
    duplicate_missing_pairs = [{"feature_a": names[i], "feature_b": names[j], "correlation": float(corr[i,j])}
                               for i in range(raw_width,width) for j in range(i+1,width)
                               if np.isfinite(corr[i,j]) and abs(corr[i,j]) > 1-1e-10]
    result = {
        "horizon": horizon, "latest_fit_cutoff": str(cutoff.date()), "ranking_as_of": manifest["as_of"],
        "training_rows": n, "training_signal_first": str(train.date.min().date()),
        "training_signal_last": str(train.date.max().date()),
        "training_label_end_last": str(train.label_end.max().date()),
        "training_grid": f"Original global session modulo {horizon}=0; finite targets; label_end strictly before cutoff",
        "sampled_approximation": False,
        "preprocessing": "Exact original full-training 1%/99% clipping, median imputation, population standardization; missing flags appended without standardization",
        "input_features": len(features), "retained_features": raw_width,
        "transformed_columns": width, "constant_transformed_columns": [names[i] for i in range(width) if not active[i]],
        "saved_coefficient_max_abs_difference": difference,
        "coefficient_validation_tolerance": 1e-12,
        "transformed_l2_norm_expected": float(np.sqrt(n)),
        "norm_interpretation": "All nonconstant standardized numeric features have the same centered L2 norm sqrt(n); compare absolute standardized coefficients instead. These are predictive associations, not causal or independent feature importance.",
        "top5_absolute_standardized_coefficients": coef_table.nlargest(5,"absolute_coefficient").to_dict(orient="records"),
        "top5_pairwise_correlations": pairs[:5],
        "top5_vif_47_numeric": coef_table.nlargest(5,"vif_47_numeric_features").to_dict(orient="records"),
        "top5_vif_full_design": coef_table.nlargest(5,"vif_conditioning_on_missing_indicators").to_dict(orient="records"),
        "perfectly_correlated_missing_indicator_pairs": duplicate_missing_pairs,
        "full_nonconstant_correlation_rank": int(np.linalg.matrix_rank(corr[np.ix_(active,active)], tol=1e-10)),
        "full_nonconstant_columns": int(active.sum()),
        "vif_note": "VIF is an unpenalized design diagnostic, not ridge coefficient variance. Full-design VIF controls for all nonconstant missing flags using pseudoinverse because some flags are duplicates. Redundant and constant flags do not imply ridge fitting failure.",
        "max_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        "elapsed_seconds": time.monotonic()-started,
    }
    (out / "feature_diagnostics.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    progress(f"completed; coefficient max difference {difference:.3g}")
    print(json.dumps(result, indent=2, allow_nan=False), flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", default="data/processed_wrds_2019_2026")
    parser.add_argument("--research-dir", default="reports/volatility_2025_2026/h20")
    parser.add_argument("--output-dir", default="reports/volatility_2025_2026/strategy_diagnostics")
    parser.add_argument("--batch-size", type=int, default=128)
    run(**vars(parser.parse_args()))
