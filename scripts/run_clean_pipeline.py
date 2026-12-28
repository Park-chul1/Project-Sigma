from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from factor_pipeline.wrds_client import (
    WRDSClient, download_nasdaq_membership, download_security_metadata,
    download_daily_bars, download_fundamentals, iter_daily_bars, merge_price_processing,
)
from factor_pipeline.universe import (
    build_nasdaq_membership_mask, exclude_bottom_market_cap, validate_wrds_source,
)
from factor_pipeline.panel import bars_long_to_panel, build_tradable_mask, compute_forward_returns, delisting_dates
from factor_pipeline.price_volume_factors import build_price_volume_factors
from factor_pipeline.fundamental_factors import build_ttm_financials, fundamentals_to_daily, build_fundamental_factors
from factor_pipeline.preprocess import apply_universe_mask, build_exposure_tensor
from factor_pipeline.estimation import estimate_factor_returns
from factor_pipeline.diagnostics import array_summary, factor_diagnostics, save_json


def parse_args():
    p = argparse.ArgumentParser(description="Compustat/WRDS historical NASDAQ price+fundamental factor pipeline")
    p.add_argument("--start", default="2019-01-01")
    p.add_argument("--end", default="2024-12-31")
    p.add_argument("--wrds-username", default=None, help="WRDS username; defaults to WRDS_USERNAME")
    p.add_argument("--out-dir", default="data/processed_wrds")
    p.add_argument("--cache-dir", default="data/cache_wrds")
    p.add_argument("--data-only", action="store_true",
                   help="Save WRDS source data and TTM fundamentals for research, without return-factor estimation; use a new output directory")
    p.add_argument("--stream-daily-bars", action="store_true",
                   help="With --data-only, normalize one company batch at a time and sort monthly on disk instead of retaining full daily history in RAM")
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
    p.add_argument("--ambiguous-fundamentals", choices=["error", "drop"], default="error",
                   help="Reject conflicting company/report periods (default), or audit and omit all rows for those periods with strict consecutive-quarter TTM")
    p.add_argument("--min-factor-coverage", type=float, default=0.02, help="Drop factors with lower processed finite coverage")
    p.add_argument("--max-factor-corr", type=float, default=0.999,
                   help="Drop later factors whose abs correlation with an earlier kept factor is at least this value; use 0 to disable")
    p.add_argument("--corr-min-overlap", type=int, default=100,
                   help="Minimum finite pair observations required before applying the factor correlation filter")
    p.add_argument("--no-fill-missing-exposures", action="store_true", help="Keep NaNs in X after preprocessing instead of neutral 0 fill")
    p.add_argument("--no-cache", action="store_true", help="Disable parquet dataset caches")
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


def _progress(message: str) -> None:
    print(f"[WRDS pipeline] {message}", file=sys.stderr, flush=True)


def _save_source_data(out_dir, membership, bars, fin_flat, tickers_df, dates, min_quarters,
                      require_consecutive_quarters=False):
    membership.to_parquet(out_dir / "nasdaq_membership.parquet", index=False)
    if bars is not None:
        bars.to_parquet(out_dir / "daily_bars.parquet", index=False)
    if not fin_flat.empty:
        fin_flat.to_parquet(out_dir / "financials_flat.parquet", index=False)
    else:
        (out_dir / "financials_flat.parquet").unlink(missing_ok=True)
    _progress(f"Building TTM fundamentals from {len(fin_flat):,} quarterly rows")
    fin_model = build_ttm_financials(fin_flat, min_quarters=min_quarters,
                                   require_consecutive_quarters=require_consecutive_quarters)
    if not fin_model.empty:
        fin_model.to_parquet(out_dir / "financials_ttm.parquet", index=False)
    else:
        (out_dir / "financials_ttm.parquet").unlink(missing_ok=True)
    tickers_df.to_csv(out_dir / "tickers.csv", index=False)
    pd.DataFrame({"date": dates}).to_csv(out_dir / "dates.csv", index=False)
    return fin_model


def _stream_daily_bars(client, membership, start, end, out_dir):
    """Bound RAM by a company batch/month, preserving globally sorted output.

    Stage on the output filesystem (not a potentially RAM-backed /tmp). Only
    publish the final parquet after every batch, validation and monthly sort
    succeeds. A failed run leaves the query caches and any prior output intact.
    """
    import pyarrow as pa
    import pyarrow.dataset as ds
    import pyarrow.parquet as pq

    rows, usable_rows = 0, 0
    dates, audits, schemas = set(), [], []
    with TemporaryDirectory(prefix=".daily-bars-", dir=out_dir) as work:
        stage = Path(work) / "batches"
        stage.mkdir()
        for number, batch in enumerate(iter_daily_bars(client, membership, start, end), 1):
            validate_wrds_source(batch, "Daily bars")
            usable = np.ones(len(batch), dtype=bool)
            for field in ("adj_close", "volume", "market_cap"):
                values = pd.to_numeric(batch[field], errors="coerce").to_numpy(dtype=float, na_value=np.nan)
                usable &= np.isfinite(values) & (values > 0)
            usable_rows += int(usable.sum())
            rows += len(batch)
            dates.update(pd.to_datetime(batch["date"]).dt.normalize().unique())
            audits.append(batch.attrs.get("price_processing", {}))
            table = pa.Table.from_pandas(batch, preserve_index=False).replace_schema_metadata(None)
            schemas.append(table.schema)
            pq.write_table(table, stage / f"batch-{number:04d}.parquet", row_group_size=32768)
            _progress(f"Staged daily batch {number}: {len(batch):,} rows; total {rows:,}")
            del batch, table, usable, values
            gc.collect()
            pa.default_memory_pool().release_unused()
        if not usable_rows:
            raise ValueError("No source rows with positive finite adjusted close, volume and market cap; inspect source price normalization before saving research inputs")
        axis = pd.DatetimeIndex(sorted(dates), name="date")
        price_processing = merge_price_processing(audits)
        schema = pa.unify_schemas(schemas, promote_options="permissive")
        dataset = ds.dataset(stage, format="parquet", schema=schema)
        schema = schema.with_metadata({
            b"PANDAS_ATTRS": json.dumps({"price_processing": price_processing}).encode("utf-8"),
        })
        temporary = Path(work) / "daily_bars.parquet"
        written = 0
        with pq.ParquetWriter(temporary, schema) as writer:
            for month in axis.to_period("M").unique():
                first, after = month.start_time, (month + 1).start_time
                scanner = dataset.scanner(
                    filter=(ds.field("date") >= first.to_pydatetime()) & (ds.field("date") < after.to_pydatetime()),
                    use_threads=False, batch_readahead=1, fragment_readahead=1,
                )
                table = scanner.to_table()
                frame = table.to_pandas().sort_values(["date", "ticker"]).reset_index(drop=True)
                del table, scanner
                if frame.duplicated(["date", "ticker"]).any():
                    raise ValueError("Duplicate security/date bars across daily batches")
                table = pa.Table.from_pandas(frame, schema=schema, preserve_index=False)
                writer.write_table(table, row_group_size=32768)
                written += len(frame)
                if month.month in (6, 12) or month == axis[-1].to_period("M"):
                    _progress(f"Sorted daily bars through {month}: {written:,}/{rows:,} rows")
                del frame, table
                gc.collect()
                pa.default_memory_pool().release_unused()
        if written != rows:
            raise ValueError(f"Daily streaming row count changed: {rows} -> {written}")
        temporary.replace(out_dir / "daily_bars.parquet")
    return rows, axis, price_processing


def _fundamental_policy_summary(fin_flat, fin_model, strict_ttm):
    return {
        "ambiguity": fin_flat.attrs.get("ambiguity_audit", {}),
        "ambiguity_audit_file": "financials_ambiguous_periods.csv",
        "require_consecutive_quarters": strict_ttm,
        "ttm_rule": ("Four consecutive fiscal quarters and adjacent period-end gaps of 80–105 days; incomplete windows remain missing."
                     if strict_ttm else "Existing latest-four-known-quarter rule."),
        "ttm_continuity_audit": fin_model.attrs.get("ttm_continuity_audit", {}),
        "daily_missing_values": "Existing fieldwise forward-fill retains prior known values when a newer field is missing; no newly invented values.",
        "universe": "Ambiguous financial periods do not remove companies or their price observations.",
    }


def main():
    args = parse_args()
    if pd.Timestamp(args.start) > pd.Timestamp(args.end):
        raise ValueError("--start must be on or before --end")
    if args.horizon < 1:
        raise ValueError("--horizon must be positive")
    if args.financial_lag_days < 1 or args.financial_lookback_days < 0:
        raise ValueError("financial lag must be positive and lookback nonnegative")
    out_dir = Path(args.out_dir)
    if args.stream_daily_bars and not args.data_only:
        raise ValueError("--stream-daily-bars requires --data-only")
    if args.data_only:
        if args.run_diagnostics:
            raise ValueError("--data-only cannot run return-factor diagnostics")
        # A source refresh must never make old return-factor arrays appear current.
        if (out_dir / "pipeline_summary.json").exists() or any(out_dir.glob("*.npy")):
            raise ValueError("--data-only requires a new output directory without a completed summary or model arrays")
    out_dir.mkdir(parents=True, exist_ok=True)
    strict_ttm = args.ambiguous_fundamentals == "drop"
    if strict_ttm and args.ttm_min_quarters != 4:
        raise ValueError("--ambiguous-fundamentals drop requires --ttm-min-quarters 4")
    financial_report_start = (
        pd.Timestamp(args.start) - pd.Timedelta(days=args.financial_lookback_days)
    ).date().isoformat()
    with WRDSClient(
        wrds_username=args.wrds_username,
        cache_dir=Path(args.cache_dir),
        use_cache=not args.no_cache,
    ) as client:
        _progress(f"Loading historical NASDAQ membership for {args.start} through {args.end}")
        membership = download_nasdaq_membership(client, args.start, args.end)
        validate_wrds_source(membership, "NASDAQ membership")
        _progress(f"Loading security metadata for {len(membership):,} membership intervals")
        tickers_df = download_security_metadata(client, membership)
        validate_wrds_source(tickers_df, "Security metadata")
        tickers_df = tickers_df.sort_values("ticker").reset_index(drop=True)
        tickers = tickers_df["ticker"].astype(str).tolist()
        if len(tickers) != len(set(tickers)):
            raise ValueError("WRDS security identifiers must be unique")
        _progress(f"Loading daily bars for {len(tickers):,} historical securities")
        if args.stream_daily_bars:
            n_daily_rows, dates, price_processing = _stream_daily_bars(
                client, membership, args.start, args.end, out_dir)
            bars = None
        else:
            bars = download_daily_bars(client, membership, args.start, args.end)
            validate_wrds_source(bars, "Daily bars")
            n_daily_rows = len(bars)
            price_processing = bars.attrs.get("price_processing", {})
        if args.data_only and bars is not None:
            usable = np.ones(len(bars), dtype=bool)
            for field in ("adj_close", "volume", "market_cap"):
                values = pd.to_numeric(bars[field], errors="coerce").to_numpy(dtype=float, na_value=np.nan)
                usable &= np.isfinite(values) & (values > 0)
            if not usable.any():
                raise ValueError("No source rows with positive finite adjusted close, volume and market cap; inspect source price normalization before saving research inputs")
            del usable, values
        _progress(f"Loaded {n_daily_rows:,} daily rows; loading quarterly fundamentals")
        fin_flat = download_fundamentals(
            client, membership, financial_report_start, args.end,
            lag_days=args.financial_lag_days,
            duplicate_policy=args.ambiguous_fundamentals,
            ambiguity_audit=lambda frame: frame.to_csv(out_dir / "financials_ambiguous_periods.csv", index=False),
        )
        audit = fin_flat.attrs.get("ambiguity_audit", {})
        _progress(f"Financial ambiguity policy={args.ambiguous_fundamentals}: {audit.get('omitted_rows', 0):,} rows omitted from {audit.get('ambiguous_periods', 0):,} ambiguous periods")

    if args.data_only:
        if fin_flat.empty:
            raise ValueError("Data-only research inputs require nonempty quarterly fundamentals")
        # Match bars_long_to_panel's observed-session axis without allocating its
        # many dense date x security price matrices.
        if bars is not None:
            dates = pd.DatetimeIndex(sorted(pd.to_datetime(bars["date"]).dt.normalize().unique()), name="date")
        fin_model = _save_source_data(
            out_dir, membership, bars, fin_flat, tickers_df, dates, args.ttm_min_quarters,
            require_consecutive_quarters=strict_ttm,
        )
        if fin_model.empty:
            raise ValueError("Data-only research inputs require nonempty TTM fundamentals")
        save_json({
            "artifact_scope": "research_source_data_only",
            "data_policy": {
                "source": "compustat_wrds",
                "prices": "Compustat sec_dprc through WRDS; split-adjusted daily OHLC/volume with separate raw prices and same-day market_cap.",
                "fundamentals": "Compustat fundq; reported availability plus lag fallback; quarterly flows converted to trailing four quarters. Standard Compustat may contain restatements and is not a vintage filing database.",
                "universe": "All Compustat-covered historical NASDAQ securities (EXCHG=14); no current-active-only filter or fixed top-N selection.",
                "bottom_market_cap_fraction": 0.20,
                "filter_application": "Source data retain all historical issues and bars; research runners reconstruct per-date membership, capitalization and tradability masks.",
                "cache": "Only query-keyed Compustat/WRDS caches; old vendor caches are never reused.",
            },
            "params": vars(args),
            "n_dates": len(dates),
            "n_tickers": len(tickers),
            "n_daily_rows": n_daily_rows,
            "n_membership_intervals": len(membership),
            "n_financial_rows_flat": len(fin_flat),
            "n_financial_rows_model": len(fin_model),
            "price_processing": price_processing,
            "financial_processing": _fundamental_policy_summary(fin_flat, fin_model, strict_ttm),
            "return_factor_estimation_performed": False,
        }, out_dir / "pipeline_summary.json")
        _progress(f"Saved research source data: {len(dates):,} sessions, {len(tickers):,} securities to {out_dir}")
        return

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

    fin_model = _save_source_data(
        out_dir, membership, bars, fin_flat, tickers_df, dates, args.ttm_min_quarters,
        require_consecutive_quarters=strict_ttm,
    )
    fund_daily = fundamentals_to_daily(fin_model, dates, tickers) if not fin_model.empty else {}

    pv_factors = build_price_volume_factors(panel)
    fundamental_factors = build_fundamental_factors(
        fund_daily, panel["raw_close"], market_cap=caps.reindex(index=dates, columns=tickers),
    ) if fund_daily else {}
    factors = apply_universe_mask({**pv_factors, **fundamental_factors}, tradable_mask_df)

    X, factor_names, preprocess_diag = build_exposure_tensor(
        factors,
        min_names=args.min_names,
        min_factor_coverage=args.min_factor_coverage,
        fill_missing=not args.no_fill_missing_exposures,
        max_factor_corr=args.max_factor_corr,
        corr_min_overlap=args.corr_min_overlap,
    )
    max_abs_forward_return = args.max_abs_forward_return if args.max_abs_forward_return > 0 else None
    r_df = compute_forward_returns(
        panel["adj_close"],
        horizon=args.horizon,
        max_abs_return=max_abs_forward_return,
        ticker_metadata=tickers_df,
    ).where(tradable_mask_df)
    r = r_df.to_numpy(dtype=float)
    terminal_return_mask = np.zeros_like(tradable_mask)
    for i, event in enumerate(delisting_dates(tickers_df, tickers)):
        if pd.notna(event):
            terminal_return_mask[:-args.horizon, i] = (
                (dates[:-args.horizon] < event) & (dates[args.horizon:] >= event)
            )
    terminal_return_mask &= np.isfinite(r)
    ridge_value = parse_ridge(args.ridge)
    f, ridge_diag = estimate_factor_returns(
        X,
        r,
        min_names=args.min_names,
        ridge=ridge_value,
        universe_mask=tradable_mask,
        ridge_grid=parse_ridge_grid(args.ridge_grid),
        ridge_selection="gcv" if ridge_value == "auto" else "fixed",
        solver=args.ridge_solver,
        n_jobs=args.estimation_workers,
        return_diagnostics=True,
    )

    np.save(out_dir / "X.npy", X)
    np.save(out_dir / "r.npy", r)
    np.save(out_dir / "factor_returns.npy", f)
    np.save(out_dir / "tradable_mask.npy", tradable_mask)
    np.save(out_dir / "terminal_return_mask.npy", terminal_return_mask)
    # Old targets may have the same dimensions after a source/ranking refresh.
    # They must be regenerated from the newly estimated factors.
    for name in ("weights.npy", "positions.npy", "scores.npy", "f_pred.npy"):
        (out_dir / name).unlink(missing_ok=True)
    pd.DataFrame({"factor": factor_names}).to_csv(out_dir / "factor_names.csv", index=False)
    factor_diagnostics(factors).to_csv(out_dir / "factor_diagnostics_raw.csv", index=False)
    preprocess_diag.to_csv(out_dir / "factor_diagnostics_preprocessed.csv", index=False)
    ridge_diag.insert(0, "date", dates.to_numpy())
    ridge_diag.to_csv(out_dir / "ridge_diagnostics.csv", index=False)

    selected = ridge_diag["selected_ridge"].replace([np.inf, -np.inf], np.nan).dropna()
    ridge_summary = {
        "mode": "gcv" if ridge_value == "auto" else "fixed",
        "solver": args.ridge_solver,
        "fixed_lambda": None if ridge_value == "auto" else float(ridge_value),
        "grid": parse_ridge_grid(args.ridge_grid),
        "finite_dates": int(selected.size),
        "median_selected_lambda": float(selected.median()) if not selected.empty else None,
        "min_selected_lambda": float(selected.min()) if not selected.empty else None,
        "max_selected_lambda": float(selected.max()) if not selected.empty else None,
    }

    summary = {
        "data_policy": {
            "source": "compustat_wrds",
            "prices": "Compustat sec_dprc through WRDS; split-adjusted daily OHLC/volume with separate raw prices and same-day market_cap.",
            "fundamentals": "Compustat fundq; reported availability plus lag fallback; quarterly flows converted to trailing four quarters. Standard Compustat may contain restatements and is not a vintage filing database.",
            "look_ahead_bias_control": "Historical NASDAQ exchange intervals, same-date capitalization, and backward-only financial availability; no future ranking window.",
            "universe": "All Compustat-covered historical NASDAQ securities (EXCHG=14); no current-active-only filter or fixed top-N selection.",
            "bottom_market_cap_fraction": 0.20,
            "tradable_mask": "Per-date membership, positive market cap excluding bottom ceil(20%), positive price/volume, and no confirmed inactivation on/before the signal date.",
            "delisting_recovery_fraction": 0.50,
            "delisting": "Compustat security inactivation date/reason is the termination proxy; recover 50% of the final valid pre-event price. Index/exchange departures and missing quotes alone are not termination events.",
            "cache": "Only query-keyed Compustat/WRDS caches; old vendor caches are never reused.",
        },
        "params": vars(args),
        "n_dates": len(dates),
        "n_tickers": len(tickers),
        "n_membership_intervals": int(len(membership)),
        "n_financial_rows_flat": int(len(fin_flat)),
        "n_financial_rows_model": int(len(fin_model)),
        "price_processing": bars.attrs.get("price_processing", {}),
        "financial_processing": _fundamental_policy_summary(fin_flat, fin_model, strict_ttm),
        "n_factors_raw": len(factors),
        "n_factors_kept": len(factor_names),
        "n_factors": len(factor_names),
        "max_abs_forward_return": max_abs_forward_return,
        "price_volume_factors": list(pv_factors.keys()),
        "fundamental_factors": list(fundamental_factors.keys()),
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
        "factor_filtering": {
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
    print(f"done: {out_dir}")
    print(f"X={X.shape}, r={r.shape}, factor_returns={f.shape}, factors={len(factor_names)}")

    # Optional: run post-pipeline ridge diagnostics
    if args.run_diagnostics:
        from factor_pipeline.diagnostics_ridge import run_estimation_diagnostics
        diagnostics_out = args.diagnostics_output_dir or str(out_dir / "diagnostics")
        lambdas = [float(x.strip()) for x in args.diagnostics_lambdas.split(",")]
        run_estimation_diagnostics(
            X=X,
            r=r,
            valid_mask=tradable_mask,
            lambdas=lambdas,
            factor_names=factor_names,
            output_dir=diagnostics_out,
            min_names=args.min_names,
        )


if __name__ == "__main__":
    main()
