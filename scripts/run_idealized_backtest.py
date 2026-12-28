"""Run the documented frictionless CRSP research simulation.

This uses existing model/selection/execution functions, preserves missing prices,
and writes a separate research report. It never submits orders or rewrites X.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
from html import escape
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backtests import close_to_next_open_daily as bt
from factor_pipeline.signals import predict_factor_returns
from factor_pipeline.panel import corporate_action_values
from factor_pipeline.universe import (build_nasdaq_membership_mask, exclude_bottom_market_cap,
                                      validate_wrds_source, validate_fundamentals_link_method)


def performance(returns: np.ndarray) -> dict:
    r = np.asarray(returns, dtype=float)
    if r.size == 0 or not np.isfinite(r).all():
        raise ValueError("Performance requires finite complete-window daily returns")
    if (r <= -1).any():
        raise ValueError("Portfolio ruin requires separate accounting; cannot compound this scenario")
    equity = np.cumprod(1 + r)
    peak = np.maximum.accumulate(np.r_[1., equity])[1:]
    std = float(r.std(ddof=1)) if len(r) > 1 else 0.
    return {"observations": len(r), "cumulative_return": float(equity[-1] - 1),
            "annualized_return": float(equity[-1] ** (252 / len(r)) - 1),
            "annualized_volatility": std * np.sqrt(252),
            "sharpe_zero_risk_free": float(r.mean() / std * np.sqrt(252)) if std > 0 else None,
            "max_drawdown": float(np.min(equity / peak - 1)),
            "positive_day_fraction": float((r > 0).mean())}


def sensitivity(returns: np.ndarray, assumed_gross: np.ndarray) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fixed-weight directional outcomes for missing positions, not probability bounds."""
    metrics, paths = [], {}
    for name, assumption in [("zero_return_base", 0.), ("adverse_10pct", -.10),
                             ("favorable_10pct", .10), ("adverse_50pct", -.50),
                             ("favorable_50pct", .50)]:
        path = returns + assumption * assumed_gross
        metrics.append({"scenario": name, "directional_missing_position_return": assumption,
                        **performance(path)})
        paths[name] = path
    return pd.DataFrame(metrics), pd.DataFrame(paths)


def run(config_path: Path) -> None:
    config = json.loads(config_path.read_text())
    cfg = bt.config_from_dict(config)
    if cfg.simulation_mode != "idealized" or cfg.missing_price_policy != "zero_return":
        raise ValueError("This research runner requires explicit idealized/zero_return settings")
    if any(x is not None for x in [cfg.volatility_target_annual, cfg.max_daily_var,
                                  cfg.max_drawdown_limit, cfg.turnover_cap]) or cfg.max_leverage_multiplier != 1:
        raise ValueError("This research protocol requires disabled dynamic risk/turnover controls")
    for destination in (cfg.out_dir, cfg.reports_dir):
        if destination.exists() and any(destination.iterdir()):
            raise ValueError(f"Refusing to overwrite an existing research run: {destination}. Use new output/report directories.")
    target_availability = bt.validate_model_target_availability(cfg.input_dir, cfg)
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    cfg.reports_dir.mkdir(parents=True, exist_ok=True)
    link_method = validate_fundamentals_link_method(cfg.input_dir, cfg.fundamentals_link_method)
    metadata = pd.read_csv(cfg.input_dir / "tickers.csv", dtype={"ticker": str, "symbol": str})
    rebuild_path = cfg.input_dir / "corporate_action_rebuild.json"
    rebuild = json.loads(rebuild_path.read_text()) if rebuild_path.exists() else {}
    exposure_rebuilt = (cfg.input_dir / "exposure_rebuild.json").exists()
    experiment_path = cfg.input_dir / "model_experiment.json"
    model_experiment = json.loads(experiment_path.read_text()) if experiment_path.exists() else None
    validate_wrds_source(metadata, "idealized research security metadata")
    tickers = metadata.ticker.tolist()
    all_dates = pd.DatetimeIndex(pd.to_datetime(pd.read_csv(cfg.input_dir / "dates.csv").date))
    selected = np.flatnonzero((all_dates >= cfg.start_date) & (all_dates <= cfg.end_date))
    dates = all_dates[selected]
    complete_count = len(dates) - cfg.holding_period_days - 1
    if complete_count < 1:
        raise ValueError("No complete next-open to following-open holding window")
    f = np.load(cfg.input_dir / "factor_returns.npy")
    f_pred = predict_factor_returns(f, method=cfg.forecast_method, lookback=cfg.lookback,
                                   ewma_halflife=cfg.ewma_halflife, min_periods=cfg.min_periods,
                                   label_delay_sessions=cfg.label_delay_sessions)
    X = np.load(cfg.input_dir / "X.npy", mmap_mode="r")
    alpha = np.empty((len(dates), len(tickers)))
    for i, t in enumerate(selected):
        alpha[i] = bt.compute_alpha_and_contributions(X[t:t + 1], f_pred[t:t + 1])[0][0]
    del X
    print("Calculated scores from the selected exposure tensor and past-only 20-day EWMA", flush=True)
    execution_path = cfg.execution_bars_path or cfg.daily_bars_path
    if execution_path != cfg.daily_bars_path:
        raise ValueError("This protocol expects one CRSP panel with raw and adjusted prices")
    panels = bt.load_daily_price_panels(execution_path, dates, tickers)
    membership = pd.read_parquet(cfg.input_dir / "nasdaq_membership.parquet")
    validate_wrds_source(membership, "idealized research historical membership")
    member_mask = build_nasdaq_membership_mask(membership, dates, tickers)
    cap_mask = exclude_bottom_market_cap(panels["market_cap"], member_mask).to_numpy(dtype=bool)
    pit, pit_warnings, _ = bt.build_point_in_time_universe_mask(metadata, dates, tickers)
    tradable = np.load(cfg.input_dir / "tradable_mask.npy", mmap_mode="r")[selected] & cap_mask & pit
    dollar_volume = (panels.get("raw_close", panels["close"]) * panels.get("raw_volume", panels["volume"])).to_numpy()
    weights, filters = bt.build_daily_weights(alpha, tradable, dollar_volume, cfg,
                                             price=panels["raw_close"].to_numpy())
    weights[complete_count:] = 0.  # Never substitute same-day close at the final boundary.
    planned = weights.copy()
    realized, prices, warnings = bt.compute_execution_returns(
        weights, dates, panels, None, cfg, tickers=tickers, return_panels=panels,
        ticker_metadata=metadata)
    active = np.abs(weights) > 1e-12
    assert np.isfinite(realized[active]).all()
    assert np.array_equal(weights[active], planned[active])  # No reweighting after missing entries/exits.
    r, turnover, costs, penalties = bt.portfolio_pnl(weights, realized, cfg)
    r = np.where(active.any(axis=1), r, 0.)[:complete_count]
    assert not costs.any() and not penalties.any()
    assumed = prices.assumed_zero_exit_return.to_numpy().reshape(weights.shape)
    assumed_gross = np.where(assumed, np.abs(weights), 0).sum(axis=1)[:complete_count]
    equity = np.cumprod(1 + r)
    daily = pd.DataFrame({"signal_date": dates[:complete_count],
        "execution_date": dates[1:complete_count + 1],
        "exit_date": dates[1 + cfg.holding_period_days:complete_count + 1 + cfg.holding_period_days],
        "portfolio_return": r, "cumulative_return": equity - 1,
        "hypothetical_equity": cfg.initial_equity * equity,
        "turnover": turnover[:complete_count], "transaction_cost": costs[:complete_count],
        "gross_exposure": np.abs(weights).sum(axis=1)[:complete_count],
        "net_exposure": weights.sum(axis=1)[:complete_count],
        "number_long": (weights > 0).sum(axis=1)[:complete_count],
        "number_short": (weights < 0).sum(axis=1)[:complete_count],
        "assumed_zero_exit_count": assumed.sum(axis=1)[:complete_count],
        "assumed_zero_exit_gross_exposure": assumed_gross})
    # Save all selected position observations, including genuinely unfilled entries.
    flat = np.flatnonzero(np.abs(planned.reshape(-1)) > 1e-12)
    outcomes = prices.iloc[flat].copy()
    outcomes["ticker"] = np.asarray(tickers)[outcomes.ticker_index.to_numpy(dtype=int)]
    outcomes["planned_weight"] = planned.reshape(-1)[flat]
    outcomes["weight"] = weights.reshape(-1)[flat]
    outcomes["modeled_security_return"] = realized.reshape(-1)[flat]
    outcomes["portfolio_return_contribution"] = outcomes.weight * outcomes.modeled_security_return.fillna(0)
    outcomes["status"] = np.select([
        outcomes.weight.eq(0), outcomes.assumed_zero_exit_return, outcomes.delisting_settlement],
        ["unfilled_entry", "assumed_zero_exit_return", "retrospective_terminal_value"], default="observed_price_return")
    missing = outcomes.loc[outcomes.assumed_zero_exit_return].copy()
    assert missing.exit_price.isna().all()
    assert not missing.delisting_settlement.any()
    assert missing.weight.ne(0).all() and missing.modeled_security_return.eq(0).all()
    # Re-estimated coefficients may select different positions and missing exits.
    # Their count is measured from this run, never forced to the baseline count.
    sens, sens_daily = sensitivity(r, assumed_gross)
    sens_daily.insert(0, "execution_date", daily.execution_date)
    stats = performance(r)
    stats.update(average_daily_half_turnover=float(daily.turnover.mean()),
                 median_daily_half_turnover=float(daily.turnover.median()),
                 average_daily_traded_notional=float(2 * daily.turnover.mean()))
    protocol = {
        "label": "Retrospective CRSP terminal-value research; zero ordinary missing-exit returns",
        "simulation_mode": "idealized", "tradable_performance_claim": False,
        "costs": "Zero transaction costs, slippage, market impact, financing and stock-borrow costs",
        "missing_exits": "0% security return, retaining original weights; prices stay missing; no held-inventory/capital tracking beyond the planned exit",
        "missing_entries": "Unfilled; their weight remains uninvested and other weights are not renormalized",
        "confirmed_delistings": "Terminal economic value = exact last exchange close on delistingdt times (1 + CRSP delret). CIZ terminal-return rows are excluded. Unknown terminal values fail for active holdings; zero value is valid for delret=-1.",
        "terminal_value_timing": "Retrospective event valuation; payment dates, cash availability, successor-stock delivery and borrow obligations are not modeled. The event-date mark is not a cash settlement or executable liquidation.",
        "terminal_label_availability": rebuild.get("terminal_label_availability", "Preexisting coefficients: historical 50% terminal labels remain in the model. This run is only a fixed-model terminal-value sensitivity."),
        "selection": "Existing 8-bps effective alpha floor, signal-day $1m raw price times raw volume, $5 raw price, historical Nasdaq membership, bottom 20% capitalization excluded",
        "boundary": "Only complete next-open to following-open windows; final 2025-12-31 entry excluded, no same-day-close fallback",
        "forecast": f"Most recent 20 available daily style slopes, exponential weights with 20-session half-life, minimum 5 estimates; label delay {cfg.label_delay_sessions} sessions; 2023 warmup retained. No market intercept forecast.",
        "target_availability": target_availability,
        "model_experiment": model_experiment,
        "validation_limit": ("Fixed 45-factor schema with no full-period coverage/correlation selection; known multiclass valuation ratios quarantined. Current Compustat histories may be restated and release timestamps do not verify every field. This is not an untouched whole-pipeline holdout." if exposure_rebuilt else "Factor coverage/correlation selection used the full panel; current Compustat histories may be restated. This is not an untouched whole-pipeline holdout."),
        "exposure_version": "Xv2: corrected economic definitions, finite-only preprocessing, contiguous TTM and fixed schema" if exposure_rebuilt else "Original exposure tensor",
        "sensitivity": "Fixed weights and dates; every missing position hypothetically gains/loses 10% or 50% of its absolute notional. Illustrative assumptions, not statistical bounds.",
        "turnover": "Half-turnover = 0.5 times the sum of absolute target-weight changes; full traded notional is twice this. Includes initial entry, excludes final liquidation; previous weights are not price-drift adjusted.",
        "roadmap": "docs/idealized_backtest.md"}
    summary = {"created_at_utc": datetime.now(timezone.utc).isoformat(), "protocol": protocol,
        "config_file": str(config_path), "config": asdict(cfg), "fundamentals_link_method": link_method,
        "metrics": stats, "first_entry_date": str(daily.execution_date.iloc[0].date()),
        "last_entry_date": str(daily.execution_date.iloc[-1].date()),
        "last_exit_date": str(daily.exit_date.iloc[-1].date()),
        "planned_position_observations": len(outcomes), "filled_position_observations": int(outcomes.weight.ne(0).sum()),
        "unfilled_position_observations": int(outcomes.weight.eq(0).sum()),
        "zero_assumption_count": len(missing), "zero_assumption_signal_days": int(missing.signal_date.nunique()),
        "zero_assumption_max_daily_gross_exposure": float(assumed_gross.max()),
        "confirmed_delisting_terminal_values": int((outcomes.delisting_settlement & outcomes.weight.ne(0)).sum()),
        "warnings": pit_warnings + warnings,
        "source_model_modified": (cfg.input_dir / "corporate_action_rebuild.json").exists()}
    daily.to_csv(cfg.out_dir / "daily_returns.csv", index=False)
    outcomes.to_csv(cfg.out_dir / "position_outcomes.csv", index=False)
    corporate_action_values(panels["close"], metadata).to_csv(cfg.out_dir / "corporate_action_audit.csv", index=False)
    missing.to_csv(cfg.out_dir / "missing_exit_assumptions.csv", index=False)
    sens.to_csv(cfg.out_dir / "sensitivity.csv", index=False)
    sens_daily.to_csv(cfg.out_dir / "sensitivity_daily_returns.csv", index=False)
    filters.to_csv(cfg.out_dir / "selection_diagnostics.csv", index=False)
    for filename, value in [("summary.json", summary), ("metadata.json", protocol), ("config.json", asdict(cfg))]:
        (cfg.out_dir / filename).write_text(json.dumps(value, indent=2, default=str) + "\n")
    make_report(cfg, daily, sens, summary)
    print(json.dumps({"metrics": stats, "zero_assumption_count": len(missing),
                      "report": str(cfg.reports_dir / 'report.html')}, indent=2), flush=True)


def make_report(cfg, daily, sens, summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(pd.to_datetime(daily.exit_date), daily.hypothetical_equity, color="#1b5e83")
    ax.axhline(cfg.initial_equity, color="#888", linewidth=.8, linestyle="--")
    ax.set(title="Idealized gross equity — missing exits assigned zero return",
           xlabel="Exit date", ylabel="Hypothetical portfolio value ($)")
    ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(cfg.reports_dir / "equity.png", dpi=150)
    plt.close(fig)
    stats = summary["metrics"]
    table = pd.DataFrame([("Cumulative return", f"{stats['cumulative_return']:.2%}"),
        ("Annualized return", f"{stats['annualized_return']:.2%}"),
        ("Annualized volatility", f"{stats['annualized_volatility']:.2%}"),
        ("Sharpe (zero risk-free rate)", f"{stats['sharpe_zero_risk_free']:.3f}"),
        ("Maximum drawdown", f"{stats['max_drawdown']:.2%}"),
        ("Average daily turnover (half absolute weight change)", f"{stats['average_daily_half_turnover']:.2%}"),
        ("Average daily traded notional / equity", f"{stats['average_daily_traded_notional']:.2%}"),
        ("Complete holding intervals", stats['observations'])], columns=["Metric", "Hypothetical result"])
    st = sens[["scenario", "cumulative_return", "sharpe_zero_risk_free", "max_drawdown"]].copy()
    for col in ["cumulative_return", "max_drawdown"]:
        st[col] = st[col].map(lambda x: f"{x:.2%}")
    st.sharpe_zero_risk_free = st.sharpe_zero_risk_free.map(lambda x: f"{x:.3f}")
    notes = "".join(f"<li><strong>{escape(k.replace('_', ' ').capitalize())}:</strong> {escape(v)}</li>"
                    for k, v in summary['protocol'].items() if isinstance(v, str) and k not in {'label','roadmap'})
    roadmap_link = escape(os.path.relpath(ROOT / "docs/idealized_backtest.md", cfg.reports_dir))
    artifact_links = {name: escape(os.path.relpath(cfg.out_dir / name, cfg.reports_dir))
                      for name in ["summary.json", "daily_returns.csv", "missing_exit_assumptions.csv"]}
    body = f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Idealized CRSP backtest assumptions and results</title>
<style>body{{font:16px/1.55 system-ui,sans-serif;max-width:1050px;margin:35px auto;padding:0 24px;color:#23313f}}table{{border-collapse:collapse;width:100%}}td,th{{padding:10px;text-align:left;border-bottom:1px solid #cbd5df}}th{{background:#edf3f8}}.note{{padding:18px;background:#fff3dc;border-left:4px solid #ad7300}}img{{max-width:100%}}a{{color:#145b88}}</style>
<h1>Idealized CRSP backtest assumptions and results</h1>
<p class="note"><strong>Exploratory gross performance.</strong> Costs are zero; {summary['zero_assumption_count']} missing exits receive assumed zero returns at their original weights. These results do not establish executable trading performance.</p>
<p>Entry dates {summary['first_entry_date']} through {summary['last_entry_date']}; final exit {summary['last_exit_date']}. The existing 20-day EWMA, 45-factor model, bottom-20% capitalization exclusion and $1m signal-day liquidity filter remain in use.</p>
{table.to_html(index=False,escape=True)}<img src="equity.png" alt="Hypothetical gross equity curve under zero-cost and zero-missing-return assumptions">
<h2>Missing-return sensitivity</h2><p>All dates and weights stay fixed. Adverse and favorable scenarios apply losses or gains of 10% or 50% of each missing position's absolute notional, including the appropriate short direction. They are illustrative assumptions, not probability intervals or performance bounds.</p>
{st.to_html(index=False,escape=True)}<h2>Assumptions</h2><ul>{notes}</ul>
<p>{summary['zero_assumption_count']} assumptions affect {summary['zero_assumption_signal_days']} signal dates. Maximum affected daily gross weight: {summary['zero_assumption_max_daily_gross_exposure']:.2%}. Retrospectively valued terminal events: {summary['confirmed_delisting_terminal_values']}.</p>
<h2>Make the simulation less ideal</h2><p>The <a href="{roadmap_link}">historical research protocol and realism checklist</a> records the deferred position/cash ledger, halt handling, execution capacity, spreads, borrow costs, corporate actions and validation work. Its original 50% recovery accounting is superseded by the terminal-value protocol described above.</p>
<p><a href="{artifact_links['summary.json']}">Full metrics and configuration</a> · <a href="{artifact_links['daily_returns.csv']}">Daily returns</a> · <a href="{artifact_links['missing_exit_assumptions.csv']}">Every assumed exit</a></p></html>'''
    (cfg.reports_dir / "report.html").write_text(body)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/idealized_crsp_ewma20.json"))
    run(parser.parse_args().config)
