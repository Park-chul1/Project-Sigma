from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from uuid import uuid4

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from factor_pipeline.wrds_client import (
    SOURCE, WRDSClient, download_nasdaq_membership, download_security_metadata,
    download_daily_bars, download_fundamentals,
)
from factor_pipeline.universe import (
    build_nasdaq_membership_mask, exclude_bottom_market_cap, validate_wrds_source,
)
from factor_pipeline.panel import bars_long_to_panel, build_tradable_mask, compute_forward_returns, delisting_dates, corporate_action_values, TERMINAL_VALUE_POLICY
from factor_pipeline.price_volume_factors import build_price_volume_factors
from factor_pipeline.fundamental_factors import build_ttm_financials, fundamentals_to_daily, build_fundamental_factors, build_multiclass_issuer_mask
from factor_pipeline.preprocess import build_exposure_tensor
from factor_pipeline.estimation import estimate_factor_returns
from factor_pipeline.diagnostics import array_summary, factor_diagnostics, save_json


def parse_args():
    p = argparse.ArgumentParser(description="CRSP/WRDS historical NASDAQ prices with linked Compustat fundamentals and factor regression")
    p.add_argument("--start", default="2019-01-01")
    p.add_argument("--end", default="2024-12-31")
    p.add_argument("--wrds-username", default=None, help="WRDS username; defaults to WRDS_USERNAME")
    p.add_argument("--fundamentals-link-method", default="historical_cusip", choices=["ccm", "historical_cusip"],
                   help="Link PERMNO to Compustat using licensed CCM or an independently constructed historical CUSIP match")
    p.add_argument("--out-dir", default="data/processed_crsp")
    p.add_argument("--cache-dir", default="data/cache_crsp")
    p.add_argument("--min-names", type=int, default=30)
    p.add_argument("--ridge", default="1e-4",
                   help="Fixed ridge lambda, or 'auto' to select lambda date-by-date with GCV")
    p.add_argument("--ridge-grid", default=None,
                   help="Comma-separated lambda grid for --ridge auto, e.g. 1e-6,1e-5,1e-4,1e-3")
    p.add_argument("--ridge-solver", default="qr", choices=["qr", "normal"],
                   help="qr solves the augmented ridge least-squares system")
    p.add_argument("--estimation-workers", type=int, default=1,
                   help="Parallel worker threads for date-by-date factor return estimation")
    p.add_argument("--horizon", type=int, default=1, choices=[1],
                   help="Daily factor forecasts require a one-session return horizon")
    p.add_argument(
        "--max-abs-forward-return",
        type=float,
        default=1.0,
        help="Drop forward returns whose absolute value exceeds this threshold; use <=0 to disable",
    )
    p.add_argument("--financial-lookback-days", type=int, default=550,
                   help="Extra report-period history before --start used to seed quarterly TTM values")
    p.add_argument("--financial-lag-days", type=int, default=60, help="Availability lag when Compustat rdq is missing")
    p.add_argument("--ttm-min-quarters", type=int, default=4,
                   help="Minimum quarterly rows required to build a TTM flow value")
    p.add_argument("--min-factor-coverage", type=float, default=0.02, help="Drop factors with lower processed finite coverage")
    p.add_argument("--max-factor-corr", type=float, default=0.999,
                   help="Drop later factors whose abs correlation with an earlier kept factor is at least this value; use 0 to disable")
    p.add_argument("--corr-min-overlap", type=int, default=100,
                   help="Minimum finite pair observations required before applying the factor correlation filter")
    p.add_argument("--no-fill-missing-exposures", action="store_true", help="Keep NaNs in X after preprocessing instead of neutral 0 fill")
    p.add_argument("--no-cache", action="store_true", help="Disable parquet dataset caches")
    p.add_argument("--refresh", action="store_true",
                   help="Redownload the full requested window, renew query caches, and rebuild factors and regression")
    p.add_argument("--run-diagnostics", action="store_true", help="Run post-pipeline ridge diagnostics")
    p.add_argument("--diagnostics-lambdas", default="0,1e-8,1e-6,1e-4,1e-2,1e-1",
                   help="Comma-separated lambda values for diagnostics")
    p.add_argument("--diagnostics-output-dir", default=None,
                   help="Output directory for diagnostics. Default: <out-dir>/diagnostics")
    return p.parse_args()

def parse_ridge(value: str) -> float | str:
    return "auto" if str(value).lower() == "auto" else float(value)


def parse_ridge_grid(value: str | None) -> list[float] | None:
    if not value:
        return None
    return [float(x.strip()) for x in value.split(",") if x.strip()]


def main():
    args = parse_args()
    if pd.Timestamp(args.start) > pd.Timestamp(args.end):
        raise ValueError("--start must be on or before --end")
    if args.horizon < 1:
        raise ValueError("--horizon must be positive")
    if args.financial_lag_days < 1 or args.financial_lookback_days < 0:
        raise ValueError("financial lag must be positive and lookback nonnegative")
    destination = Path(args.out_dir).resolve()
    if destination == ROOT or ROOT.is_relative_to(destination):
        raise ValueError("--out-dir must be a dedicated generated-data directory, not the repository or an ancestor")
    if destination.exists() and not destination.is_dir():
        raise ValueError("--out-dir must be a directory")
    cache_dir = Path(args.cache_dir).resolve()
    if cache_dir == destination or cache_dir.is_relative_to(destination):
        raise ValueError("--cache-dir must be outside --out-dir")
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Publish a complete build only after downloads, regression and requested
    # diagnostics succeed. A failed refresh leaves the previous run intact.
    with TemporaryDirectory(prefix=f".{destination.name}.build-", dir=destination.parent) as temporary:
        stage = Path(temporary)
        run_pipeline(args, stage)
        backup = publish_output(stage, destination)
    print(f"done: {destination}")
    if backup is not None:
        print(f"previous outputs preserved: {backup}")


def publish_output(stage: Path, destination: Path) -> Path | None:
    backup = None
    if destination.exists():
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        backup = destination.with_name(f"{destination.name}.backup-{stamp}-{uuid4().hex[:8]}")
        destination.rename(backup)
    try:
        stage.rename(destination)
    except BaseException:
        if backup is not None:
            backup.rename(destination)
        raise
    return backup


def save_link_audit(
    audit: dict, out_dir: Path, dates: pd.DatetimeIndex, tickers: list[str],
    eligible: pd.DataFrame, tradable: pd.DataFrame, method: str,
    market_cap: pd.DataFrame | None = None,
) -> dict:
    """Persist identifier evidence and distinguish link coverage from financial coverage."""
    audit_dir = out_dir / "fundamental_link_audit"
    audit_dir.mkdir(parents=True, exist_ok=True)
    summary = dict(audit.get("summary", {}))
    summary["method"] = method
    summary["coverage_definition"] = (
        "A matched security-day has an accepted effective identifier link. "
        "This does not imply an available quarterly statement or finite fundamental factor."
    )
    for name, frame in audit.items():
        if isinstance(frame, pd.DataFrame):
            frame.to_parquet(audit_dir / f"{name}.parquet", index=False)
            frame.to_csv(audit_dir / f"{name}.csv", index=False)
    links = audit.get("links")
    if isinstance(links, pd.DataFrame) and {"ticker", "link_start_date", "link_end_date"}.issubset(links):
        intervals = links[["ticker", "link_start_date", "link_end_date"]].rename(
            columns={"link_start_date": "from_date", "link_end_date": "thru_date"},
        ).copy()
        intervals["from_date"] = pd.to_datetime(intervals["from_date"]).fillna(dates[0])
        intervals["thru_date"] = pd.to_datetime(intervals["thru_date"])
        linked = build_nasdaq_membership_mask(intervals, dates, tickers)
        coverage = pd.DataFrame({
            "date": dates,
            "eligible_securities": eligible.sum(axis=1).to_numpy(),
            "linked_eligible_securities": (eligible & linked).sum(axis=1).to_numpy(),
            "tradable_securities": tradable.sum(axis=1).to_numpy(),
            "linked_tradable_securities": (tradable & linked).sum(axis=1).to_numpy(),
        })
        caps = market_cap.reindex(index=dates, columns=tickers).to_numpy(dtype=float) if market_cap is not None else None
        if caps is not None:
            summary["market_cap_coverage_definition"] = "Sum of linked observed capitalization divided by total observed capitalization across the selected security-days"
        for label in ("eligible", "tradable"):
            total = int(coverage[f"{label}_securities"].sum())
            matched = int(coverage[f"linked_{label}_securities"].sum())
            summary[f"{label}_security_days"] = total
            summary[f"linked_{label}_security_days"] = matched
            summary[f"linked_{label}_security_day_fraction"] = matched / total if total else None
            if caps is not None:
                valid = (eligible if label == "eligible" else tradable).to_numpy(dtype=bool) & np.isfinite(caps) & (caps > 0)
                cap_total = np.sum(caps, axis=1, where=valid, initial=0.)
                cap_matched = np.sum(caps, axis=1, where=valid & linked.to_numpy(dtype=bool), initial=0.)
                coverage[f"{label}_market_cap"] = cap_total
                coverage[f"linked_{label}_market_cap"] = cap_matched
                coverage[f"linked_{label}_market_cap_fraction"] = np.divide(
                    cap_matched, cap_total, out=np.full(len(dates), np.nan), where=cap_total > 0,
                )
                summary[f"linked_{label}_market_cap_fraction"] = float(cap_matched.sum() / cap_total.sum()) if cap_total.sum() > 0 else None
        coverage.to_csv(audit_dir / "coverage_by_date.csv", index=False)
        summary["eligible_definition"] = "Historical NASDAQ membership after the bottom-20% same-date market-cap exclusion"
        summary["tradable_definition"] = "Eligible securities with valid price/volume and no confirmed delisting at the signal date"
    save_json(summary, audit_dir / "summary.json")
    return summary


def run_pipeline(args, out_dir: Path):
    financial_report_start = (
        pd.Timestamp(args.start) - pd.Timedelta(days=args.financial_lookback_days)
    ).date().isoformat()
    with WRDSClient(
        wrds_username=args.wrds_username,
        cache_dir=Path(args.cache_dir),
        use_cache=not args.no_cache,
        refresh_cache=args.refresh,
        fundamentals_link_method=args.fundamentals_link_method,
    ) as client:
        print(f"Downloading historical NASDAQ membership: {args.start} through {args.end}", flush=True)
        membership = download_nasdaq_membership(client, args.start, args.end)
        validate_wrds_source(membership, "NASDAQ membership")
        tickers_df = download_security_metadata(client, membership)
        validate_wrds_source(tickers_df, "Security metadata")
        tickers_df = tickers_df.sort_values("ticker").reset_index(drop=True)
        tickers = tickers_df["ticker"].astype(str).tolist()
        if len(tickers) != len(set(tickers)):
            raise ValueError("WRDS security identifiers must be unique")
        print(f"Downloading CRSP daily bars for {len(tickers):,} securities", flush=True)
        bars = download_daily_bars(client, membership, args.start, args.end)
        validate_wrds_source(bars, "Daily bars")
        print(f"Downloaded {len(bars):,} daily bars; downloading linked fundamentals", flush=True)
        fin_flat = download_fundamentals(
            client, membership, financial_report_start, args.end,
            lag_days=args.financial_lag_days,
        )
        link_audit = getattr(client, "link_audit", {})
    if fin_flat.empty:
        raise ValueError("No linked Compustat fundamentals were returned; refusing to publish a price-only model")

    print("Building price panels and the historical NASDAQ market-cap mask", flush=True)
    panel = bars_long_to_panel(bars, tickers=tickers)
    dates = panel["adj_close"].index
    caps = bars.pivot(index="date", columns="ticker", values="market_cap")
    caps.index = pd.to_datetime(caps.index).normalize()
    members = build_nasdaq_membership_mask(membership, dates, tickers)
    cap_mask = exclude_bottom_market_cap(caps, members)
    tradable_mask_df = build_tradable_mask(panel) & cap_mask
    for row in tickers_df.itertuples(index=False):
        delisted = pd.to_datetime(getattr(row, "delisted_utc", None), errors="coerce")
        if pd.notna(delisted):
            tradable_mask_df.loc[dates >= delisted, row.ticker] = False
    tradable_mask = tradable_mask_df.to_numpy(dtype=bool)
    if not tradable_mask.any():
        raise ValueError("No eligible NASDAQ securities after market-cap and tradability filters")
    link_summary = save_link_audit(
        link_audit, out_dir, dates, tickers, cap_mask, tradable_mask_df, args.fundamentals_link_method,
        market_cap=caps,
    )
    del link_audit

    membership.to_parquet(out_dir / "nasdaq_membership.parquet", index=False)
    bars.to_parquet(out_dir / "daily_bars.parquet", index=False)
    del bars, members, cap_mask
    n_financial_rows_flat = len(fin_flat)
    if not fin_flat.empty:
        fin_flat.to_parquet(out_dir / "financials_flat.parquet", index=False)
    else:
        (out_dir / "financials_flat.parquet").unlink(missing_ok=True)
    print(f"Building quarterly TTM values from {n_financial_rows_flat:,} linked financial rows", flush=True)
    fin_model = build_ttm_financials(fin_flat, min_quarters=args.ttm_min_quarters)
    del fin_flat
    n_financial_rows_model = len(fin_model)
    if fin_model.empty:
        raise ValueError("No usable Compustat financial history remains; refusing to publish a price-only model")
    if not fin_model.empty:
        fin_model.to_parquet(out_dir / "financials_ttm.parquet", index=False)
    else:
        (out_dir / "financials_ttm.parquet").unlink(missing_ok=True)
    fund_daily = fundamentals_to_daily(fin_model, dates, tickers) if not fin_model.empty else {}
    multiclass_mask = build_multiclass_issuer_mask(fin_model, dates, tickers, caps)
    np.save(out_dir / "multiclass_issuer_mask.npy", multiclass_mask.to_numpy(dtype=bool))
    del fin_model

    print("Constructing price/volume and fundamental factors", flush=True)
    pv_factors = build_price_volume_factors(panel)
    fundamental_factors = build_fundamental_factors(
        fund_daily, panel["raw_close"], market_cap=caps.reindex(index=dates, columns=tickers),
        multiclass_mask=multiclass_mask,
    ) if fund_daily else {}
    if not any(np.isfinite(frame.to_numpy()).any() for frame in fundamental_factors.values()):
        raise ValueError("No finite fundamental factors; refusing to publish a price-only model")
    price_volume_names = list(pv_factors)
    fundamental_names = list(fundamental_factors)
    factors = {**pv_factors, **fundamental_factors}
    del pv_factors, fundamental_factors, fund_daily, caps
    # Replace each raw panel in turn instead of retaining both entire factor
    # dictionaries. Keep the original masking and float64 calculations.
    for name in list(factors):
        factors[name] = factors[name].where(tradable_mask_df)
    n_factors_raw = len(factors)
    factor_diagnostics(factors).to_csv(out_dir / "factor_diagnostics_raw.csv", index=False)
    max_abs_forward_return = args.max_abs_forward_return if args.max_abs_forward_return > 0 else None
    r_df = compute_forward_returns(
        panel["adj_close"],
        horizon=args.horizon,
        max_abs_return=max_abs_forward_return,
        ticker_metadata=tickers_df,
    ).where(tradable_mask_df)
    r = r_df.to_numpy(dtype=float)
    corporate_action_values(panel["adj_close"], tickers_df).to_csv(out_dir / "corporate_action_audit.csv", index=False)
    terminal_return_mask = np.zeros_like(tradable_mask)
    for i, event in enumerate(delisting_dates(tickers_df, tickers)):
        if pd.notna(event):
            terminal_return_mask[:-args.horizon, i] = (
                (dates[:-args.horizon] < event) & (dates[args.horizon:] >= event)
            )
    terminal_return_mask &= np.isfinite(r)
    # Final event values can be learned after the nominal next-day return.
    # Saved CRSP metadata has no available-at timestamp: withhold these labels
    # from online fitting, while preserving their economic values in r/P&L.
    training_mask = tradable_mask & ~terminal_return_mask
    del panel, r_df
    print(f"Preprocessing {n_factors_raw} factors and assembling X[{len(dates)}, {len(tickers)}, K]", flush=True)
    X, factor_names, preprocess_diag = build_exposure_tensor(
        factors,
        min_names=args.min_names,
        min_factor_coverage=args.min_factor_coverage,
        fill_missing=not args.no_fill_missing_exposures,
        max_factor_corr=args.max_factor_corr,
        corr_min_overlap=args.corr_min_overlap,
        consume_input=True,
        fixed_schema=True,
    )
    del factors
    kept_fundamental_names = [name for name in factor_names if name in fundamental_names]
    if not kept_fundamental_names:
        raise ValueError("No fundamental factors survived coverage and correlation filtering; refusing to publish a price-only model")
    fundamental_coverage = preprocess_diag.loc[preprocess_diag["factor"].isin(fundamental_names)].copy()
    fundamental_coverage.to_csv(out_dir / "fundamental_factor_coverage.csv", index=False)
    print(f"X assembled: {X.shape}; estimating daily factor returns", flush=True)
    ridge_value = parse_ridge(args.ridge)
    f, ridge_diag = estimate_factor_returns(
        X,
        r,
        min_names=args.min_names,
        ridge=ridge_value,
        universe_mask=training_mask,
        ridge_grid=parse_ridge_grid(args.ridge_grid),
        ridge_selection="gcv" if ridge_value == "auto" else "fixed",
        solver=args.ridge_solver,
        n_jobs=args.estimation_workers,
        return_diagnostics=True,
    )
    if not np.isfinite(f).any():
        raise ValueError("No finite factor regressions; expand the date window or check coverage and --min-names before publishing")

    np.save(out_dir / "X.npy", X)
    np.save(out_dir / "r.npy", r)
    np.save(out_dir / "factor_returns.npy", f)
    np.save(out_dir / "tradable_mask.npy", tradable_mask)
    np.save(out_dir / "terminal_return_mask.npy", terminal_return_mask)
    np.save(out_dir / "training_mask.npy", training_mask)
    # Old targets may have the same dimensions after a source/ranking refresh.
    # They must be regenerated from the newly estimated factors.
    for name in ("weights.npy", "positions.npy", "scores.npy", "f_pred.npy"):
        (out_dir / name).unlink(missing_ok=True)
    tickers_df.to_csv(out_dir / "tickers.csv", index=False)
    pd.DataFrame({"date": dates}).to_csv(out_dir / "dates.csv", index=False)
    pd.DataFrame({"factor": factor_names}).to_csv(out_dir / "factor_names.csv", index=False)
    preprocess_diag.to_csv(out_dir / "factor_diagnostics_preprocessed.csv", index=False)
    ridge_diag.insert(0, "date", dates.to_numpy())
    ridge_diag.to_csv(out_dir / "ridge_diagnostics.csv", index=False)

    selected = ridge_diag["selected_ridge"].replace([np.inf, -np.inf], np.nan).dropna()
    ridge_summary = {
        "mode": "gcv" if ridge_value == "auto" else "fixed",
        "solver": args.ridge_solver,
        "fixed_lambda": None if ridge_value == "auto" else float(ridge_value),
        "grid": parse_ridge_grid(args.ridge_grid),
        "finite_dates": int(np.isfinite(f).all(axis=1).sum()),
        "selected_lambda_dates": int(selected.size),
        "median_selected_lambda": float(selected.median()) if not selected.empty else None,
        "min_selected_lambda": float(selected.min()) if not selected.empty else None,
        "max_selected_lambda": float(selected.max()) if not selected.empty else None,
    }

    summary = {
        "data_policy": {
            "source": SOURCE,
            "prices": "CRSP CIZ through WRDS; split-adjusted daily OHLC/volume with separate raw prices and same-day market_cap. Regression retains adjusted-price returns, not CRSP total returns.",
            "fundamentals": (
                "Compustat fundq through effective "
                + ("licensed CCM links" if args.fundamentals_link_method == "ccm" else "independently constructed historical CUSIP links")
                + " to PERMNO; reported availability plus lag fallback; quarterly flows converted to trailing four quarters. "
                "Standard Compustat may contain restatements and is not a vintage filing database."
            ),
            "fundamentals_link_method": args.fundamentals_link_method,
            "look_ahead_bias_control": "Historical NASDAQ exchange intervals, same-date capitalization, and backward-only financial availability; no future ranking window.",
            "universe": "All CRSP-covered historical NASDAQ securities (primaryexch=Q); no current-active-only filter or fixed top-N selection.",
            "bottom_market_cap_fraction": 0.20,
            "tradable_mask": "Per-date membership, positive market cap excluding bottom ceil(20%), positive price/volume, and no confirmed inactivation on/before the signal date.",
            "terminal_value_policy": TERMINAL_VALUE_POLICY,
            "terminal_label_availability": "All terminal labels withheld from rolling factor fitting because verified available-at timestamps are absent; retained in r and execution P&L.",
            "delisting": "Final exchange close on delistingdt times (1 + CRSP delret), once only; CIZ terminal rows excluded. Unknown actual outcomes/bases remain missing and are listed in corporate_action_audit.csv. Event valuation does not imply immediately available cash. Exchange departures/missing quotes are not termination events.",
            "cache": "Only query-keyed CRSP/WRDS caches; old vendor caches are never reused. --refresh bypasses cached queries.",
        },
        "built_at_utc": datetime.now(timezone.utc).isoformat(),
        "observed_start": dates.min().date().isoformat(),
        "observed_end": dates.max().date().isoformat(),
        "params": vars(args),
        "n_dates": len(dates),
        "n_tickers": len(tickers),
        "n_membership_intervals": int(len(membership)),
        "n_financial_rows_flat": n_financial_rows_flat,
        "n_financial_rows_model": n_financial_rows_model,
        "n_factors_raw": n_factors_raw,
        "n_factors_kept": len(factor_names),
        "n_factors": len(factor_names),
        "max_abs_forward_return": max_abs_forward_return,
        "price_volume_factors": price_volume_names,
        "fundamental_factors": fundamental_names,
        "kept_fundamental_factors": kept_fundamental_names,
        "n_fundamental_factors_raw": len(fundamental_names),
        "n_fundamental_factors_kept": len(kept_fundamental_names),
        "fundamental_link_audit": link_summary,
        "X": array_summary("X", X),
        "r": array_summary("r", r),
        "factor_returns": array_summary("factor_returns", f),
        "ridge": ridge_summary,
        "estimation_workers": args.estimation_workers,
        "tradable_mask": {
            "shape": list(tradable_mask.shape),
            "true_count": int(tradable_mask.sum()),
            "true_ratio": float(tradable_mask.mean()) if tradable_mask.size else 0.0,
        },
        "training_mask": {
            "true_count": int(training_mask.sum()),
            "terminal_labels_withheld_without_verified_availability": int(terminal_return_mask.sum()),
        },
        "factor_filtering": {
            "fixed_predeclared_schema": True,
            "selection": "All 45 declared factors retained in source order; no full-window coverage/correlation selection. Unavailable values remain neutral after preprocessing.",
            "known_multiclass_issuer_security_days_quarantined": int(multiclass_mask.to_numpy().sum()),
            "min_factor_coverage": args.min_factor_coverage,
            "max_factor_corr": args.max_factor_corr,
            "corr_min_overlap": args.corr_min_overlap,
            "fill_missing_exposures_after_zscore": not args.no_fill_missing_exposures,
            "kept_factors": factor_names,
            "dropped_factors": preprocess_diag.loc[~preprocess_diag["kept"], "factor"].tolist() if not preprocess_diag.empty else [],
            "high_corr_dropped_factors": preprocess_diag.loc[preprocess_diag["drop_reason"].eq("high_corr"), "factor"].tolist() if not preprocess_diag.empty else [],
        },
    }
    save_json(summary, out_dir / "pipeline_summary.json")
    print(f"X={X.shape}, r={r.shape}, factor_returns={f.shape}, factors={len(factor_names)}")

    # Optional: run post-pipeline ridge diagnostics
    if args.run_diagnostics:
        from factor_pipeline.diagnostics_ridge import run_estimation_diagnostics
        diagnostics_out = out_dir / "diagnostics"
        if args.diagnostics_output_dir:
            requested = Path(args.diagnostics_output_dir).resolve()
            destination = Path(args.out_dir).resolve()
            diagnostics_out = out_dir / requested.relative_to(destination) if requested.is_relative_to(destination) else requested
        lambdas = [float(x.strip()) for x in args.diagnostics_lambdas.split(",")]
        diagnostics = run_estimation_diagnostics(
            X=X,
            r=r,
            valid_mask=training_mask,
            lambdas=lambdas,
            factor_names=factor_names,
            output_dir=diagnostics_out,
            min_names=args.min_names,
        )
        if diagnostics_out.is_relative_to(out_dir):
            # The build directory is renamed on publication; persisted links
            # must refer to the final location rather than its temporary name.
            published = Path(args.out_dir).resolve()
            diagnostic_summary = diagnostics["summary"]
            for key in ("output_dir", "date_diagnostics_path", "factor_diagnostics_path",
                        "lambda_summary_path", "suspicious_days_path"):
                diagnostic_summary[key] = str(published / Path(diagnostic_summary[key]).relative_to(out_dir))
            save_json(diagnostic_summary, diagnostics_out / "diagnostics_summary.json")


if __name__ == "__main__":
    main()
