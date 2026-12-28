"""Offline volatility experiment using the existing WRDS pipeline artifacts."""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from factor_pipeline.panel import build_tradable_mask, delisting_dates
from factor_pipeline.universe import (
    build_nasdaq_membership_mask, exclude_bottom_market_cap, validate_wrds_source,
)
from factor_pipeline.price_volume_factors import build_price_volume_factors
from factor_pipeline.fundamental_factors import fundamentals_to_daily, build_fundamental_factors
from factor_pipeline.volatility_research import (
    make_samples, matured_history, LogExpansionRidge, walk_forward, evaluate, similar_history,
)


def _read_price_panels(path, dates, tickers, batch_size=65536):
    """Scatter bounded Parquet batches without materializing the long history.

    A single boolean per panel cell detects duplicates even when they fall
    in different row groups. The source/date checks apply before security
    selection, as in the original full-frame reader.
    """
    import pyarrow.parquet as pq

    dates = pd.DatetimeIndex(pd.DatetimeIndex(dates).to_numpy(), name="date")
    securities = pd.Index(tickers, name="ticker")
    if dates.has_duplicates or not dates.is_monotonic_increasing:
        raise ValueError("dates.csv must contain unique increasing sessions")
    if securities.has_duplicates:
        raise ValueError("Model security identifiers must be unique")
    fields = ("open", "high", "low", "adj_close", "volume", "raw_close", "market_cap")
    arrays = {name: np.full((len(dates), len(securities)), np.nan) for name in fields}
    seen = np.zeros((len(dates), len(securities)), dtype=bool)
    seen_dates = np.zeros(len(dates), dtype=bool)
    ignored_keys = set()
    count = 0
    source = pq.ParquetFile(path)
    for record in source.iter_batches(batch_size=batch_size, columns=["date", "ticker", "source", *fields]):
        bars = record.to_pandas()
        validate_wrds_source(bars, "Daily bars")
        bars["date"] = pd.to_datetime(bars["date"]).dt.normalize()
        bars["ticker"] = bars.ticker.astype(str)
        if bars.duplicated(["date", "ticker"]).any():
            raise ValueError("Duplicate security/date bars")
        ti = dates.get_indexer(bars.date)
        if np.any(ti < 0):
            raise ValueError("dates.csv and daily bars disagree")
        seen_dates[ti] = True
        ni = securities.get_indexer(bars.ticker)
        keep = ni >= 0
        # Preserve the legacy reindex behavior for names absent from metadata,
        # while still rejecting duplicate rows among those ignored names.
        for key in zip(ti[~keep], bars.ticker.to_numpy()[~keep]):
            if key in ignored_keys:
                raise ValueError("Duplicate security/date bars")
            ignored_keys.add(key)
        row, column = ti[keep], ni[keep]
        if seen[row, column].any():
            raise ValueError("Duplicate security/date bars")
        seen[row, column] = True
        for name in fields:
            arrays[name][row, column] = bars[name].to_numpy(dtype=float, na_value=np.nan)[keep]
        count += len(bars)
        del bars, record
    if not count:
        raise ValueError("Daily bars is empty; rebuild from Compustat/WRDS")
    if not seen_dates.all():
        raise ValueError("dates.csv and daily bars disagree")
    return {name: pd.DataFrame(values, index=dates, columns=securities, copy=False)
            for name, values in arrays.items()}


def _add_batched_factors(samples, ti, ni, n_securities, batch_size, build_batch,
                         progress=None, label="factors"):
    """Scatter per-security factors into the original date-major sample rows.

    Every batch contains the full trading-session history. Only the security
    axis is split, so rolling windows and the 252-session growth lag are intact.
    Cross-sectional targets and market state must be computed before this step.
    """
    columns = {}
    names = None
    for start in range(0, n_securities, batch_size):
        stop = min(start + batch_size, n_securities)
        factors = build_batch(start, stop)
        if names is None:
            names = list(factors)
            columns = {"x__" + name: np.full(len(samples), np.nan) for name in names}
        elif list(factors) != names:
            raise ValueError("Factor names or order changed between security batches")
        positions = np.flatnonzero((ni >= start) & (ni < stop))
        batch_ti, batch_ni = ti[positions], ni[positions] - start
        for name, values in factors.items():
            selected = values.to_numpy()[batch_ti, batch_ni]
            selected[~np.isfinite(selected)] = np.nan
            columns["x__" + name][positions] = selected
        del factors, positions, batch_ti, batch_ni
        if progress:
            progress(f"{label}: {stop:,}/{n_securities:,} securities")
    features = list(columns)
    # Assign one column at a time and release its staging array immediately;
    # retaining the whole dictionary would duplicate every eligible feature.
    for key in features:
        samples[key] = columns.pop(key)
    return features


def run(input_dir, output_dir, horizon=5, min_train_sessions=252,
        test_sessions=21, alpha=.01, top_n=10, neighbors=30,
        lookback=20, min_coverage=.5, expansion_threshold=1.5,
        feature_batch_size=256):
    started = time.monotonic()
    def progress(message):
        print(f"[H{horizon} {time.monotonic() - started:.1f}s] {message}", file=sys.stderr, flush=True)

    root, out = Path(input_dir), Path(output_dir)
    if root.resolve() == out.resolve():
        raise ValueError("Use a separate research output directory")
    if top_n < 1 or neighbors < 1:
        raise ValueError("top_n and neighbors must be positive")
    if expansion_threshold <= 1:
        raise ValueError("Expansion threshold must be greater than one")
    if not isinstance(feature_batch_size, int) or feature_batch_size < 1:
        raise ValueError("feature_batch_size must be a positive integer")
    summary = json.loads((root / "pipeline_summary.json").read_text())
    if summary.get("data_policy", {}).get("source") != "compustat_wrds":
        raise ValueError("Rebuild WRDS artifacts; legacy source caches are not supported")
    metadata = pd.read_csv(root / "tickers.csv", dtype={"ticker": str})
    dates = pd.DatetimeIndex(pd.to_datetime(pd.read_csv(root / "dates.csv")["date"]))
    progress("loading WRDS bars and historical universe")
    panel = _read_price_panels(root / "daily_bars.parquet", dates, metadata.ticker.tolist())
    membership = pd.read_parquet(root / "nasdaq_membership.parquet")
    validate_wrds_source(membership, "NASDAQ membership")
    members = build_nasdaq_membership_mask(membership, dates, metadata.ticker.tolist())
    eligible = build_tradable_mask(panel) & exclude_bottom_market_cap(panel["market_cap"], members)
    del membership, members
    for security, event in delisting_dates(metadata, metadata.ticker.tolist()).dropna().items():
        eligible.loc[dates >= event, security] = False
        # No invented terminal volatility from the equity backtest's 50% recovery.
        panel["adj_close"].loc[dates >= event, security] = np.nan
    if not eligible.to_numpy(dtype=bool).any():
        counts = {}
        for field in ("adj_close", "volume", "market_cap"):
            values = panel[field].to_numpy()
            counts[field] = int(np.count_nonzero(np.isfinite(values) & (values > 0)))
        raise ValueError(
            "No eligible WRDS observations after NASDAQ membership, market-cap, "
            "price/volume and termination filters. Check daily_bars.parquet "
            f"normalization and coverage; positive finite cell counts: {counts}. "
            "Rebuild the input data before running the volatility experiment."
        )
    progress("assembling global labels and market-state features")
    samples, state_features = make_samples({}, panel["adj_close"], eligible, horizon, lookback,
                                           label_batch_size=feature_batch_size)
    # Keep the same sample column order as the original all-security builder.
    state_columns = {name: samples.pop(name) for name in state_features}
    ti, ni = np.where(eligible.to_numpy(dtype=bool))
    del eligible
    progress(f"building price factors for {len(dates):,} sessions and {len(metadata):,} securities in batches of {feature_batch_size}")
    def price_batch(start, stop):
        return build_price_volume_factors({
            name: panel[name].iloc[:, start:stop]
            for name in ("adj_close", "open", "high", "low", "volume")
        })
    price_features = _add_batched_factors(
        samples, ti, ni, len(metadata), feature_batch_size, price_batch, progress, "price factors")
    price_feature_count = len(price_features)
    for name in state_features:
        samples[name] = state_columns.pop(name)
    price_features += state_features
    del price_batch, state_columns
    panel = {name: panel[name] for name in ("raw_close", "market_cap")}
    gc.collect()
    financials = pd.read_parquet(root / "financials_ttm.parquet")
    if financials.empty:
        raise ValueError("Fundamental ablation requires nonempty financials_ttm.parquet")
    financials["ticker"] = financials.ticker.astype(str)
    # Date-only releases are conservatively first usable on the next session.
    financials["available_date"] = pd.to_datetime(financials.available_date) + pd.Timedelta(days=1)
    needed = {"ticker", "available_date", "assets", "current_assets", "current_liabilities",
              "equity", "debt", "cash", "revenues", "gross_profit", "operating_income",
              "net_income", "operating_cash_flow", "free_cash_flow", "shares_basic", "shares_diluted"}
    financials = financials[[c for c in financials if c in needed]]
    progress("aligning released financial statements and building fundamental factors")
    tickers = metadata.ticker.tolist()
    def fundamental_batch(start, stop):
        batch_tickers = tickers[start:stop]
        daily = fundamentals_to_daily(
            financials.loc[financials.ticker.isin(batch_tickers)], dates, batch_tickers)
        return build_fundamental_factors(
            daily, panel["raw_close"].iloc[:, start:stop],
            panel["market_cap"].iloc[:, start:stop])
    fundamental_features = _add_batched_factors(
        samples, ti, ni, len(metadata), feature_batch_size,
        fundamental_batch, progress, "fundamental factors")
    # Keep the original column order in both regression feature sets even
    # though dense price panels are now released before fundamentals are built.
    features = (price_features[:price_feature_count] + fundamental_features
                + price_features[price_feature_count:])
    samples["symbol"] = samples.security.map(metadata.set_index("ticker").get("symbol", metadata.set_index("ticker").index.to_series()))
    feature_sets = {"price": price_features, "full": features}
    del fundamental_batch, financials, panel, ti, ni
    gc.collect()
    progress(f"walk-forward regression: {len(samples):,} eligible rows, {len(features)} features")
    predictions = walk_forward(samples, feature_sets, horizon, min_train_sessions, test_sessions,
                               alpha, min_coverage, retain_features=False, progress=progress)
    progress("evaluating daily predictions and writing outputs")
    metrics = evaluate(predictions, expansion_threshold)
    if metrics.empty:
        raise ValueError("No evaluable out-of-sample labels; extend the data range")
    out.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(out / "walk_forward_predictions.csv", index=False)
    metrics.to_csv(out / "metrics_by_date.csv", index=False)
    metrics.groupby("model").mean(numeric_only=True).to_csv(out / "metrics_summary.csv")
    audit = pd.DataFrame(dict(date=samples.date, label_complete=np.isfinite(samples.log_expansion),
                             window_mature=samples.label_end.notna(),
                             past_available=np.isfinite(samples.rv_past),
                             future_available=np.isfinite(samples.rv_future)))
    audit.groupby("date")[["label_complete", "window_mature", "past_available", "future_available"]].agg(["sum", "count"]).to_csv(out / "label_coverage.csv")
    # Eventual termination status is an audit grouping only, never an input or
    # a retrospective filter. It can include confirmed events after this dataset.
    events = delisting_dates(metadata, metadata.ticker.tolist())
    audit["year"] = samples.date.dt.year
    audit["confirmed_termination"] = samples.security.map(events).notna()
    audit["mature_missing_future"] = audit.window_mature & ~audit.future_available
    coverage = audit.groupby(["year", "confirmed_termination"]).agg(
        eligible_rows=("label_complete", "size"), labeled_rows=("label_complete", "sum"),
        mature_rows=("window_mature", "sum"), mature_missing_future=("mature_missing_future", "sum"),
        past_available_rows=("past_available", "sum"),
    ).reset_index()
    coverage["termination_status"] = np.where(coverage.pop("confirmed_termination"),
                                               "confirmed_termination", "no_confirmed_termination")
    coverage["missing_past"] = coverage.eligible_rows - coverage.pop("past_available_rows")
    coverage["immature_rows"] = coverage.eligible_rows - coverage.mature_rows
    coverage["mature_missing_future_rate"] = coverage.mature_missing_future / coverage.mature_rows.replace(0, np.nan)
    coverage.to_csv(out / "label_coverage_by_year_termination.csv", index=False)
    cutoff = samples.date.max()
    # Latest scoring must use the same refit schedule as walk-forward evaluation.
    fit_cutoff = predictions.fit_cutoff.max()
    del predictions
    gc.collect()
    progress("fitting latest scheduled model and retrieving historical neighbors")
    train = matured_history(samples, fit_cutoff, horizon)
    model = LogExpansionRidge(alpha, min_coverage).fit(train, features)
    latest = samples.loc[samples.date.eq(cutoff) & np.isfinite(samples.rv_past)].copy()
    latest["pred_log_expansion"] = model.predict(latest)
    latest["pred_geometric_expansion"] = np.exp(latest.pred_log_expansion)
    latest["pred_geometric_rv"] = latest.rv_past.clip(lower=.01) * latest.pred_geometric_expansion
    latest["feature_observed_fraction"] = latest[model.features].notna().mean(axis=1)
    latest = latest.sort_values("pred_log_expansion", ascending=False)
    neighbor_frames = []
    for idx in latest.head(top_n).index:
        hits = similar_history(model, train, latest.loc[[idx]], horizon, neighbors)
        latest.loc[idx, "neighbor_count"] = len(hits)
        latest.loc[idx, "neighbor_expansion_frequency"] = hits.expansion_ratio.ge(expansion_threshold).mean()
        latest.loc[idx, "neighbor_median_expansion"] = hits.expansion_ratio.median()
        hits["query_security"] = latest.loc[idx, "security"]
        neighbor_frames.append(hits)
    columns = ["date", "security", "symbol", "rv_past", "pred_log_expansion",
               "pred_geometric_expansion", "pred_geometric_rv", "feature_observed_fraction",
               "neighbor_count", "neighbor_expansion_frequency", "neighbor_median_expansion"]
    latest.reindex(columns=columns).to_csv(out / "latest_research_ranking.csv", index=False)
    if neighbor_frames:
        pd.concat(neighbor_frames, ignore_index=True).to_csv(out / "historical_neighbors.csv", index=False)
    coefficient_names = model.features + [f + "__missing" for f in model.features]
    pd.DataFrame({"feature": coefficient_names, "coefficient": model.coef}).to_csv(out / "latest_coefficients.csv", index=False)
    manifest = dict(horizon=horizon, lookback=lookback, min_coverage=min_coverage,
                    feature_batch_size=feature_batch_size,
                    price_read_batch_rows=65536, label_batch_size=feature_batch_size,
                    ridge_batch_rows=25000,
                    ridge_solver="augmented_lstsq_with_block_qr_for_large_training_sets",
                    expansion_threshold=expansion_threshold, data_frequency="daily",
                    prediction_frequency="each eligible daily close", min_train_sessions=min_train_sessions,
                    test_sessions=test_sessions, alpha=alpha, as_of=str(cutoff.date()),
                    latest_fit_cutoff=str(fit_cutoff.date()),
                    source="compustat_wrds", target=f"log(future RMS vol / past {lookback}-session RMS vol)",
                    input_features=features, latest_selected_features=model.features,
                    latest_max_training_label_end=str(train.label_end.max()),
                    labeled_rows=int(audit.label_complete.sum()),
                    mature_missing_future=int((audit.window_mature & ~audit.future_available).sum()),
                    missing_past=int((~audit.past_available).sum()),
                    status="RESEARCH_ONLY_NO_OPTION_BACKTEST",
                    limitations=["Compustat restatements: not vintage PIT", "No option quotes or execution",
                                 "Missing/terminal windows excluded from fit; inspect coverage",
                                 "Neighbor frequencies are descriptive, not calibrated probabilities",
                                 "Feature clipping may hide extremes; audit tail robustness",
                                 "Growth factors retain existing 252-session lag approximation"])
    (out / "experiment_manifest.json").write_text(json.dumps(manifest, indent=2))
    progress(f"completed: {out}")
    return manifest


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input-dir", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--horizon", type=int, choices=[5, 20], default=5)
    p.add_argument("--min-train-sessions", type=int, default=252)
    p.add_argument("--test-sessions", type=int, default=21)
    p.add_argument("--alpha", type=float, default=.01)
    p.add_argument("--top-n", type=int, default=10)
    p.add_argument("--neighbors", type=int, default=30)
    p.add_argument("--lookback", type=int, default=20)
    p.add_argument("--min-coverage", type=float, default=.5)
    p.add_argument("--expansion-threshold", type=float, default=1.5)
    p.add_argument("--feature-batch-size", type=int, default=256,
                   help="Security columns per factor batch; preserves full histories and float64 precision")
    a = p.parse_args()
    print(json.dumps(run(**vars(a)), indent=2))
