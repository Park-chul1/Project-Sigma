"""Compare surviving model evidence without inventing missing prior arrays/P&L.

Run after tools/summarize_model_regression.py and the isolated comparison
backtest. Reads source outputs only; writes comparison artifacts separately.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from html import escape
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


def performance(frame: pd.DataFrame) -> dict:
    returns = frame["portfolio_return"].to_numpy(dtype=float)
    if not len(returns) or not np.isfinite(returns).all():
        raise ValueError("Performance requires nonempty, finite observed returns")
    equity = np.cumprod(1 + returns)
    peak = np.maximum.accumulate(np.r_[1.0, equity])[1:]
    std = float(np.std(returns, ddof=1))
    return {
        "n_days": len(returns),
        "first_execution_date": frame["execution_date"].min().date().isoformat(),
        "last_execution_date": frame["execution_date"].max().date().isoformat(),
        "cumulative_return": float(equity[-1] - 1),
        "annualized_return": float(equity[-1] ** (252 / len(returns)) - 1),
        "annualized_volatility": std * np.sqrt(252),
        "sharpe_zero_risk_free": float(returns.mean() / std * np.sqrt(252)) if std else None,
        "max_drawdown": float(np.min(equity / peak - 1)),
        "hit_rate": float(np.mean(returns > 0)),
        "average_half_notional_turnover": float(frame["turnover"].mean()),
        "total_transaction_cost_return": float(frame["transaction_cost"].sum()),
    }


def read_returns(path: Path, start: str, end_exclusive: str) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame["execution_date"] = pd.to_datetime(frame["execution_date"])
    frame = frame.loc[frame["execution_date"].ge(start) & frame["execution_date"].lt(end_exclusive)].copy()
    if frame["execution_date"].duplicated().any():
        raise ValueError("Duplicate execution dates in portfolio evidence")
    return frame.sort_values("execution_date")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default="data/comparison_previous_vs_crsp")
    parser.add_argument("--report-dir", default="reports/comparison_previous_vs_crsp")
    args = parser.parse_args()
    out = ROOT / args.out_dir
    report = ROOT / args.report_dir
    out.mkdir(parents=True, exist_ok=True)
    report.mkdir(parents=True, exist_ok=True)
    old_meta_path = ROOT / "reports/daily/2026-05-14/pipeline_metadata.json"
    old_backtest = ROOT / "reports/backtests/corrected_uncapped_terminal_20240101_20260514"
    old = json.loads(old_meta_path.read_text())
    current = json.loads((ROOT / "data/processed_crsp/pipeline_summary.json").read_text())
    regression = json.loads((out / "new_regression_summary.json").read_text())
    status = json.loads((out / "new_backtest/run_status.json").read_text())
    exit_summary_path = out / "missing_exit_diagnostics_summary.json"
    exit_summary = json.loads(exit_summary_path.read_text()) if exit_summary_path.exists() else None
    cause_path = out / "open_gap_investigation/diagnosis_summary.json"
    cause = json.loads(cause_path.read_text()) if cause_path.exists() else None
    old_factors = old["factor_names"]
    new_factors = current["factor_filtering"]["kept_factors"]
    fundamental = set(current["fundamental_factors"])
    inventory = pd.DataFrame({
        "factor": list(dict.fromkeys(old_factors + new_factors)),
    })
    inventory["previous_retained"] = inventory["factor"].isin(old_factors)
    inventory["crsp_retained"] = inventory["factor"].isin(new_factors)
    inventory["family"] = np.where(inventory["factor"].isin(fundamental), "fundamental", "price_volume")
    inventory.to_csv(out / "factor_comparison.csv", index=False)

    # The final CRSP entry exits at same-day close; the archival baseline can
    # exit at the following 2026 open. Exclude this boundary before comparison.
    old_daily = read_returns(old_backtest / "daily_returns.csv", "2024-01-01", current["observed_end"])
    old_perf = performance(old_daily)
    old_daily.to_csv(out / "previous_corrected_returns_common_window.csv", index=False)
    new_perf = None
    if status.get("portfolio_returns_published"):
        new_daily = read_returns(out / "new_backtest/daily_returns.csv", "2024-01-01", current["observed_end"])
        if not old_daily["execution_date"].reset_index(drop=True).equals(new_daily["execution_date"].reset_index(drop=True)):
            raise ValueError("Portfolio dates differ; do not silently select an easier subset")
        new_perf = performance(new_daily)

    limitations = [
        "The previous X, r and complete coefficient histories are absent; no matched-date exposure, coefficient, or old regression-fit comparisons can be reconstructed from the surviving reports.",
        "Saved universe counts cover different date windows and identifiers: prior trading symbols versus current PERMNOs. Their count difference is not a same-date coverage loss estimate.",
        "The historical code used a current active/inactive NASDAQ ticker list. The new model enforces historical NASDAQ intervals and the bottom-20% daily market-cap exclusion.",
        "Three pre-existing factor formulas now survive coverage filtering. Valuation denominators also changed from adjusted price times reported weighted-average shares to CRSP same-day capitalization.",
        "The historical comparison assigned 50% recovery to confirmed delistings. Current corporate-action accounting uses CRSP terminal values and conservative label availability; archived results do not change until explicitly rebuilt. Ordinary missing exits still require an explicit idealized placeholder or fail.",
        "The old saved run's exact regression arguments are unavailable. Its historical code defaults match current ridge1e-4, QR, minimum30 names, daily horizon and factor filters, but this does not establish the old run arguments.",
        "The new regression R-squared is in-sample, using realized forward returns to fit coefficients. It is not a forecast score or portfolio return.",
    ]
    comparison = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "baseline_metadata": str(old_meta_path.relative_to(ROOT)),
        "baseline_backtest": str(old_backtest.relative_to(ROOT)),
        "previous": {"observed_start": old["data_start_date"], "observed_end": old["data_end_date"],
                     "n_securities": old["universe_size_raw"], "identifier": "trading_symbol",
                     "n_factors": len(old_factors), "n_fundamental_factors": len(set(old_factors) & fundamental),
                     "regression_fit_common_window": None},
        "crsp": {"observed_start": current["observed_start"], "observed_end": current["observed_end"],
                 "n_securities": current["n_tickers"], "identifier": "PERMNO",
                 "n_factors": len(new_factors), "n_fundamental_factors": current["n_fundamental_factors_kept"],
                 "regression_fit_common_window": regression["windows"]["2024_2025"]},
        "additionally_retained_factors": [x for x in new_factors if x not in old_factors],
        "removed_factors": [x for x in old_factors if x not in new_factors],
        "portfolio_window": {"first_execution_date": old_perf["first_execution_date"],
                             "last_execution_date": old_perf["last_execution_date"],
                             "n_days": old_perf["n_days"],
                             "boundary_policy": "Exclude final CRSP execution date to avoid close versus next-open exit mismatch"},
        "previous_corrected_portfolio": old_perf,
        "crsp_portfolio": new_perf,
        "crsp_backtest_status": status,
        "missing_exit_diagnostics": exit_summary,
        "provider_only_comparison": False,
        "limitations": limitations,
    }
    (out / "comparison_summary.json").write_text(json.dumps(comparison, indent=2, allow_nan=False) + "\n")

    dimensions = pd.DataFrame([
        ["Historical data window", f'{old["data_start_date"]} to {old["data_end_date"]}', f'{current["observed_start"]} to {current["observed_end"]}'],
        ["Saved security columns (different windows/IDs)", f'{old["universe_size_raw"]:,} symbols', f'{current["n_tickers"]:,} PERMNOs'],
        ["Retained factors", len(old_factors), len(new_factors)],
        ["Fundamental factors", len(set(old_factors) & fundamental), current["n_fundamental_factors_kept"]],
        ["Matched-period exposure/regression comparison", "Original arrays unavailable", "Full X, returns and coefficients saved"],
        ["2024–25 mean daily in-sample R²", "Unavailable", f'{regression["windows"]["2024_2025"]["mean_daily_centered_R2"]:.2%}'],
        ["2024–25 pooled residual RMSE", "Unavailable", f'{100 * regression["windows"]["2024_2025"]["pooled_residual_rmse"]:.2f} percentage points'],
    ], columns=["Measure", "Previous saved model", "WRDS/CRSP model"])
    portfolio_rows = []
    for label, key in [("Cumulative return", "cumulative_return"), ("Annualized return", "annualized_return"),
                       ("Annualized volatility", "annualized_volatility"), ("Sharpe (zero risk-free)", "sharpe_zero_risk_free"),
                       ("Maximum drawdown", "max_drawdown")]:
        fmt = (lambda value: f"{value:.2f}") if key.startswith("sharpe") else (lambda value: f"{value:.2%}")
        portfolio_rows.append([label, fmt(old_perf[key]), fmt(new_perf[key]) if new_perf else "Not established — missing exits"])
    portfolio = pd.DataFrame(portfolio_rows, columns=["Metric", "Previous corrected backtest", "Current model"])
    dimensions.to_csv(out / "model_comparison.csv", index=False)
    portfolio.to_csv(out / "portfolio_comparison.csv", index=False)
    new_names = ", ".join(comparison["additionally_retained_factors"])
    issues = "".join(f"<li>{escape(item)}</li>" for item in limitations)
    diagnostic_path = out / "missing_exit_diagnostics.csv"
    diagnostic_link = f'<a href="../../{diagnostic_path.relative_to(ROOT)}">Missing-exit rows</a> · ' if diagnostic_path.exists() else ""
    portfolio_note = (
        f'The new backtest stopped on <strong>{status.get("missing_active_exit_positions", 0)} active missing exits</strong> after treating {status.get("unfilled_next_open_orders", 0)} missing next-open entries as unfilled, matching the old entry rule. No fabricated terminal returns were assigned and no current portfolio P&amp;L was published.'
        if new_perf is None else
        "Both portfolio series are available on identical execution dates. The policy and data differences below still prevent attributing their difference solely to the provider."
    )
    if exit_summary is not None and new_perf is None:
        portfolio_note += (
            f' The source data lack opening prices across {exit_summary["unique_missing_exit_dates"]} exit dates and '
            f'{exit_summary["unique_missing_exit_tickers"]} securities. '
        )
        if cause:
            portfolio_note += (
                f'{cause["source_price_flag_counts"].get("BA", 0)} cases contain bid/ask midpoints, not recorded closing trades. '
                f'{cause["source_price_flag_counts"].get("SU", 0)} cases have CRSP suspension flags; '
                'GH has an issuer-confirmed halt and ZVRA remains unresolved. '
                '<a href="../../data/comparison_previous_vs_crsp/open_gap_investigation/diagnosis.html">Read the source investigation.</a>'
            )
        else:
            portfolio_note += 'End-of-day marks require source price-flag verification before interpreting them as trade closes.'
    html = f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Previous model versus WRDS/CRSP</title><style>
body{{font:16px/1.55 system-ui,sans-serif;color:#17212f;background:#f4f6f8;margin:0}}main{{max-width:1080px;margin:32px auto;padding:32px;background:white;border-radius:14px}}h1{{font-size:30px;margin:0 0 12px}}h2{{font-size:21px;margin-top:32px}}p,li{{max-width:1000px}}.note{{padding:16px;border-left:4px solid #b77717;background:#fff7e9}}table{{border-collapse:collapse;width:100%;font-size:14px}}th,td{{padding:11px;text-align:left;border-bottom:1px solid #d9e0e8;vertical-align:top}}th{{background:#edf2f7}}a{{color:#1757a5}}.small{{color:#526173;font-size:13px}}@media(max-width:700px){{main{{padding:18px;margin:0}}table{{font-size:12px}}th,td{{padding:7px}}}}
</style><main><h1>Previous model versus WRDS/CRSP</h1>
<p>The refreshed model retains all 42 prior factors and adds three usable accounting factors. The available evidence does not establish improved forecast or trading performance.</p>
<p class="note">{portfolio_note}</p>
<h2>Model and data</h2>{dimensions.to_html(index=False, border=0, escape=True)}
<p>Additionally retained formulas: <strong>{escape(new_names)}</strong>. These formulas already existed; the refreshed inputs now support them.</p>
<h2>Historical trading results: context, not a completed performance comparison</h2>
<p>Execution dates {old_perf["first_execution_date"]} through {old_perf["last_execution_date"]}, {old_perf["n_days"]} observations. The last boundary entry is excluded because the two runs otherwise use different exit times. Metrics are recomputed from saved daily returns with 252-day annualization and sample volatility.</p>
{portfolio.to_html(index=False, border=0, escape=True)}
<p>The baseline is the later corrected, uncapped backtest. Earlier positive reports used different execution, cost and missing-price handling, so they are not interchangeable with this baseline.</p>
<h2>What prevents a provider-only conclusion</h2><ul>{issues}</ul>
<h2>Evidence</h2><p>{diagnostic_link}<a href="../../data/comparison_previous_vs_crsp/comparison_summary.json">Comparison JSON</a> · <a href="../../data/comparison_previous_vs_crsp/new_regression_fit.csv">Daily regression fits</a> · <a href="../../data/comparison_previous_vs_crsp/factor_comparison.csv">Factor inventory</a> · <a href="../../data/comparison_previous_vs_crsp/new_backtest/run_status.json">Backtest status</a></p>
<p class="small">Generated {escape(comparison["generated_at_utc"])}. Source model arrays and archived reports were read without modification.</p></main></html>'''
    (report / "comparison.html").write_text(html, encoding="utf-8")
    print(dimensions.to_string(index=False))
    print(portfolio.to_string(index=False))
    print(f"Saved: {report / 'comparison.html'}")


if __name__ == "__main__":
    main()
