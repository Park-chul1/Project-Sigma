"""Stream historical H20 selections and calculate event-count diagnostics.

Monetary scenarios are illustrative assumptions, not measured strategy returns.
Run from the repository root with .venv/bin/python and one BLAS thread.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
SOURCE = ROOT / "reports/volatility_2025_2026/h20/walk_forward_predictions.csv"
START, END = pd.Timestamp("2025-01-02"), pd.Timestamp("2026-10-29")
COLUMNS = ["date", "security", "symbol", "label_end", "rv_past", "rv_future",
           "log_expansion", "expansion_ratio", "pred_persistence", "pred_price", "pred_full"]


def main():
    daily, picks = [], []
    carry = pd.DataFrame()
    previous = None

    def consume(frame):
        nonlocal previous
        for date, group in frame.groupby("date", sort=False):
            if previous is not None and date <= previous:
                raise ValueError("Input is not ordered by date")
            previous = date
            if date < START or date > END:
                continue
            if group.security.duplicated().any():
                raise ValueError("Duplicate security/date")
            eligible = group.label_end.notna() & np.isfinite(group.rv_past)
            eligible &= np.isfinite(group[["pred_persistence", "pred_price", "pred_full"]]).all(axis=1)
            candidates = group.loc[eligible]
            if len(candidates) < 10 or candidates.pred_full.nunique() < 2:
                raise ValueError("Insufficient or tied candidates")
            selected = candidates.nlargest(10, "pred_full", keep="first").copy()
            observed = np.isfinite(selected.log_expansion) & np.isfinite(selected.expansion_ratio)
            selected["observed"] = observed
            selected["known_expansion"] = observed & selected.expansion_ratio.ge(1.5)
            selected["known_no_expansion"] = observed & selected.expansion_ratio.lt(1.5)
            selected["rank"] = np.arange(1, 11)
            picks.append(selected)
            daily.append({"date": date, "selected": 10,
                          "known_expansion": int(selected.known_expansion.sum()),
                          "known_no_expansion": int(selected.known_no_expansion.sum()),
                          "unknown": int((~observed).sum())})

    for chunk in pd.read_csv(SOURCE, usecols=COLUMNS, parse_dates=["date", "label_end"], chunksize=100_000):
        if not carry.empty:
            chunk = pd.concat([carry, chunk], ignore_index=True)
        boundary = chunk.date.eq(chunk.date.iloc[-1])
        consume(chunk.loc[~boundary])
        carry = chunk.loc[boundary].copy()
    if not carry.empty:
        consume(carry)
    days = pd.DataFrame(daily)
    selected = pd.concat(picks, ignore_index=True)
    count = int(days.selected.sum())
    events = int(days.known_expansion.sum())
    missing = int(days.unknown.sum())
    no_event = int(days.known_no_expansion.sum())
    assert (len(days), count, events, missing, no_event) == (458, 4580, 2459, 226, 1895)
    published = json.loads((ROOT / "reports/volatility_2025_2026/interpretation/selection_sizes_h20.json").read_text())
    expected = next(r for r in published["ex_ante_summary"] if r["model"] == "full" and r["selection"] == "top10")
    assert expected["n_selected"] == count and expected["known_expansion_count"] == events
    assert expected["missing_target_count"] == missing
    quantiles = [.05, .10, .25, .50, .75, .90, .95]
    p_low, p_high = events / count, (events + missing) / count
    counts = days.known_expansion.to_numpy()
    daily_summary = {
        "mean_known_expansions": float(counts.mean()),
        "mean_known_nonexpansions": float(days.known_no_expansion.mean()),
        "mean_unknown": float(days.unknown.mean()),
        "sample_sd_known_expansion_count": float(counts.std(ddof=1)),
        "minimum_known_expansions": int(counts.min()), "maximum_known_expansions": int(counts.max()),
        "known_expansion_count_quantiles": {str(q): float(np.quantile(counts, q)) for q in quantiles},
        "known_expansion_count_frequency": {str(k): int((counts == k).sum()) for k in range(11)},
        "fraction_of_dates_known_expansions_at_least_6": float((counts >= 6).mean()),
        "fraction_of_dates_known_expansions_at_most_3": float((counts <= 3).mean()),
        "n_dates_with_any_unknown": int((days.unknown > 0).sum()),
    }
    intervals = []
    for block in [20, 60]:
        rng = np.random.default_rng(20261201 + block)
        estimates = np.empty(2000)
        n = len(days)
        blocks = int(np.ceil(n / block))
        for i in range(len(estimates)):
            starts = rng.integers(0, n, size=blocks)
            index = ((starts[:, None] + np.arange(block)) % n).ravel()[:n]
            estimates[i] = counts[index].mean()
        intervals.append({"block_length_dates": block, "replicates": 2000,
                          "seed": 20261201 + block,
                          "mean_known_event_count_95pct_percentile_interval": np.quantile(estimates, [.025, .975]).tolist()})
    scenario = []
    for gain, loss, cost in [(.20, .20, .02), (.30, .20, .02), (.20, .30, .02), (.50, .50, .02), (.10, .20, .02)]:
        def ev(p):
            return p * gain - (1 - p) * loss - cost
        scenario.append({"gain_on_expansion_assumption": gain, "loss_on_nonexpansion_assumption": loss,
                         "round_trip_cost_assumption": cost,
                         "expected_net_return_at_p_054": ev(.54),
                         "expected_net_return_at_p_lower_bound": ev(p_low),
                         "expected_net_return_at_p_upper_bound": ev(p_high),
                         "break_even_p": (loss + cost) / (gain + loss)})
    observed = selected.loc[selected.observed]
    ratio_summaries = {}
    for group_name, group in [("all_observed", observed), ("expansion", observed.loc[observed.known_expansion]),
                              ("nonexpansion", observed.loc[observed.known_no_expansion])]:
        ratio_summaries[group_name] = {"n": len(group), "mean_expansion_ratio": float(group.expansion_ratio.mean()),
                                      "median_expansion_ratio": float(group.expansion_ratio.median()),
                                      "expansion_ratio_quantiles": {str(q): float(group.expansion_ratio.quantile(q)) for q in quantiles}}
    result = {
        "analysis": "Historical ex-ante top10 event counts; monetary payoff sensitivity only",
        "source": str(SOURCE), "model": "full H20", "threshold": 1.5,
        "start": str(START.date()), "end": str(END.date()), "n_dates": len(days),
        "selected_date_security_slots": count, "unique_securities": int(selected.security.nunique()),
        "known_expansion_count": events, "known_nonexpansion_count": no_event, "unknown_count": missing,
        "known_expansion_fraction_all_selected": p_low,
        "pooled_expansion_fraction_observed_only": events / (count - missing),
        "event_fraction_missing_outcome_identification_bounds": [p_low, p_high],
        "identification_bound_note": "Finite historical cohort bounds only: all missing non-expansions vs all expansions. Not a confidence interval or a forecast probability.",
        "daily_basket_summary": daily_summary, "mean_known_count_block_bootstrap": intervals,
        "realized_expansion_ratios": ratio_summaries,
        "monetary_expected_value": {"empirically_identified": False,
                                   "general_formula": "p * E[net payoff | expansion] + (1-p) * E[net payoff | no expansion]",
                                   "scenario_formula": "p * G - (1-p) * L - C",
                                   "scenario_units": "Fractions of capital assigned to one trade; option trade capital would be premium paid.",
                                   "scenarios": scenario,
                                   "scenario_warning": "G,L,C are invented examples for sensitivity, not estimated conditional payoffs. Expansion is not option profit or stock gain; the conditional payoffs need not even have these assumed signs.",
                                   "missing_inputs": ["Historical tradable option bid/ask chains and contract adjustments", "Dated fills and exit marks", "Conditional realized strategy P&L", "Commissions, spread, hedging costs and slippage"]},
        "method": {"selection": "Replicates existing ex-ante top10 policy: rank eligible candidates before inspecting target availability; no replacement for missing target.",
                   "chunksize": 100000, "rank_ties": "keep first input row", "block_bootstrap": "Circular moving blocks on daily basket counts; preserves within-date basket and some temporal dependence."},
        "limitations": ["Same securities repeat on adjacent dates and future 20-day windows overlap; 4580 slots are not independent trades.",
                        "Historical average count is not a calibrated forecast for the current ten securities.",
                        "Mean count uses linearity of expectation and needs no independence; binomial portfolio risk assumptions would be unjustified.",
                        "No option return backtest or live quote source exists in this experiment.",
                        "Signal uses closing data; next-session execution requires the return/volatility target to be realigned.",
                        "Missing outcome bounds do not resolve market-regime changes, revised fundamentals or strategy selection bias."]}
    OUT.mkdir(parents=True, exist_ok=True)
    days.to_csv(OUT / "expectancy_daily_baskets.csv", index=False)
    selected.to_csv(OUT / "expectancy_selected_history.csv", index=False)
    (OUT / "expectancy_analysis.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"summary": daily_summary, "event_bounds": [p_low, p_high], "payoff_scenarios": scenario,
                      "bootstrap": intervals, "ratio_summaries": ratio_summaries}, indent=2))


if __name__ == "__main__":
    main()
