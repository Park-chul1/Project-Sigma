"""Summarize historical volatility selection rates with bounded memory.

Selection sizes are diagnostics, not optimized portfolio sizes. Each date has
equal weight; overlapping forward windows are not independent trials.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.compare_volatility_research import evaluation_bounds

FORECASTS = ["pred_persistence", "pred_price", "pred_full"]
COLUMNS = ["date", "security", "label_end", "rv_past", "log_expansion", "expansion_ratio"] + FORECASTS


def summarize(predictions, start=None, end=None, threshold=1.5, chunksize=200_000):
    first, last = evaluation_bounds(start, end)
    if not np.isfinite(threshold) or threshold <= 1 or chunksize < 1:
        raise ValueError("Require threshold > 1 and positive chunksize")
    carry = pd.DataFrame()
    daily = []
    ex_ante_daily = []
    input_rows = 0
    previous_date = None

    def consume(frame):
        nonlocal previous_date
        for date, group in frame.groupby("date", sort=False):
            if previous_date is not None and date <= previous_date:
                raise ValueError("Predictions must be ordered by date")
            previous_date = date
            if (first is not None and date < first) or (last is not None and date > last):
                continue
            if group.security.duplicated().any():
                raise ValueError("Duplicate date/security predictions")
            # Rank the candidates known at the signal date before inspecting
            # future targets. Missing targets must not promote lower ranks.
            eligible = group.label_end.notna() & np.isfinite(group.rv_past)
            eligible &= np.isfinite(group[FORECASTS]).all(axis=1)
            candidates = group.loc[eligible]
            if len(candidates) >= 2:
                observed = np.isfinite(candidates.log_expansion) & np.isfinite(candidates.expansion_ratio)
                observed_count = int(observed.sum())
                known_expansions = int((observed & candidates.expansion_ratio.ge(threshold)).sum())
                universe = {
                    "candidate_rows": len(candidates), "universe_observed_target_count": observed_count,
                    "universe_missing_target_count": len(candidates) - observed_count,
                    "universe_coverage_fraction": observed_count / len(candidates),
                    "universe_known_expansion_fraction_of_all_candidates": known_expansions / len(candidates),
                    "universe_conditional_expansion_rate_among_observed": known_expansions / observed_count if observed_count else np.nan,
                }
                for model in ["price", "full"]:
                    tied = candidates["pred_" + model].nunique() < 2
                    for name, size in [("top10", 10), ("top50", 50), ("top_decile", int(np.ceil(len(candidates) / 10)))]:
                        metrics = {key: np.nan for key in (
                            "selected", "observed_target_count", "missing_target_count", "known_expansion_count",
                            "coverage_fraction", "known_expansion_fraction_of_all_selected",
                            "conditional_expansion_rate_among_observed",
                        )}
                        if not tied:
                            selected = candidates.nlargest(min(size, len(candidates)), "pred_" + model, keep="first")
                            selected_observed = np.isfinite(selected.log_expansion) & np.isfinite(selected.expansion_ratio)
                            count = int(selected_observed.sum())
                            expanded = int((selected_observed & selected.expansion_ratio.ge(threshold)).sum())
                            metrics = {
                                "selected": len(selected), "observed_target_count": count,
                                "missing_target_count": len(selected) - count, "known_expansion_count": expanded,
                                "coverage_fraction": count / len(selected),
                                "known_expansion_fraction_of_all_selected": expanded / len(selected),
                                "conditional_expansion_rate_among_observed": expanded / count if count else np.nan,
                            }
                        ex_ante_daily.append({"date": date, "year": date.year, "model": model,
                                              "selection": name, **universe, **metrics})
            valid = group.label_end.notna() & np.isfinite(group.log_expansion) & np.isfinite(group.expansion_ratio)
            valid &= np.isfinite(group[FORECASTS]).all(axis=1)
            group = group.loc[valid]
            if len(group) < 2:
                continue
            universe_rate = group.expansion_ratio.ge(threshold).mean()
            for model in ["price", "full"]:
                tied = group["pred_" + model].nunique() < 2
                for name, size in [("top10", 10), ("top50", 50), ("top_decile", int(np.ceil(len(group) / 10)))]:
                    selected = group.iloc[:0] if tied else group.nlargest(min(size, len(group)), "pred_" + model, keep="first")
                    daily.append({"date": date, "year": date.year, "model": model, "selection": name,
                                  "evaluated_rows": len(group), "selected": np.nan if tied else len(selected),
                                  "expansion_rate": selected.expansion_ratio.ge(threshold).mean(),
                                  "universe_expansion_rate": universe_rate,
                                  "mean_actual_log_expansion": selected.log_expansion.mean()})

    for chunk in pd.read_csv(predictions, usecols=COLUMNS, parse_dates=["date", "label_end"], chunksize=chunksize):
        input_rows += len(chunk)
        if chunk.date.isna().any() or not chunk.date.is_monotonic_increasing:
            raise ValueError("Predictions must have nonmissing ordered dates")
        if not carry.empty:
            if chunk.date.iloc[0] < carry.date.iloc[-1]:
                raise ValueError("Predictions must be ordered by date")
            chunk = pd.concat([carry, chunk], ignore_index=True)
        last_date = chunk.date.iloc[-1]
        boundary = chunk.date.eq(last_date)
        consume(chunk.loc[~boundary])
        carry = chunk.loc[boundary].copy()
    if not carry.empty:
        consume(carry)
    if not daily:
        raise ValueError("No complete dates in the requested evaluation window")
    daily = pd.DataFrame(daily)

    def aggregate_ex_ante(keys):
        if not ex_ante_daily:
            return []
        table = pd.DataFrame(ex_ante_daily).groupby(keys, sort=True).agg(
            n_dates=("date", "nunique"), candidate_rows=("candidate_rows", "sum"),
            mean_candidates=("candidate_rows", "mean"),
            n_selection_dates=("selected", "count"), n_selected=("selected", "sum"),
            mean_selected=("selected", "mean"),
            observed_target_count=("observed_target_count", "sum"),
            missing_target_count=("missing_target_count", "sum"),
            known_expansion_count=("known_expansion_count", "sum"),
            coverage_fraction=("coverage_fraction", "mean"),
            known_expansion_fraction_of_all_selected=("known_expansion_fraction_of_all_selected", "mean"),
            conditional_expansion_rate_among_observed=("conditional_expansion_rate_among_observed", "mean"),
            n_observed_target_dates=("conditional_expansion_rate_among_observed", "count"),
            universe_observed_target_count=("universe_observed_target_count", "sum"),
            universe_missing_target_count=("universe_missing_target_count", "sum"),
            universe_coverage_fraction=("universe_coverage_fraction", "mean"),
            universe_known_expansion_fraction_of_all_candidates=("universe_known_expansion_fraction_of_all_candidates", "mean"),
            universe_conditional_expansion_rate_among_observed=("universe_conditional_expansion_rate_among_observed", "mean"),
            n_universe_observed_target_dates=("universe_conditional_expansion_rate_among_observed", "count"),
        ).reset_index()
        table["n_unranked_dates"] = table.n_dates - table.n_selection_dates
        table["n_selection_dates_without_observed_targets"] = table.n_selection_dates - table.n_observed_target_dates
        return json.loads(table.to_json(orient="records", double_precision=15))

    def aggregate(keys):
        table = daily.groupby(keys, sort=True).agg(
            n_dates=("date", "nunique"), evaluated_rows=("evaluated_rows", "sum"),
            n_selection_dates=("expansion_rate", "count"),
            mean_selected=("selected", "mean"), expansion_rate=("expansion_rate", "mean"),
            universe_expansion_rate=("universe_expansion_rate", "mean"),
            mean_actual_log_expansion=("mean_actual_log_expansion", "mean"),
        ).reset_index()
        table["n_unranked_dates"] = table.n_dates - table.n_selection_dates
        table["lift"] = table.expansion_rate / table.universe_expansion_rate.where(table.universe_expansion_rate.gt(0))
        return json.loads(table.to_json(orient="records", double_precision=15))

    dates = daily.drop_duplicates("date")
    return {
        "source": str(Path(predictions).resolve()), "analysis": "Descriptive selection-size evaluation; no refit or tuning",
        "input_prediction_rows": input_rows, "evaluated_complete_rows": int(dates.evaluated_rows.sum()),
        "evaluated_dates": len(dates), "first_date": str(dates.date.min().date()), "last_date": str(dates.date.max().date()),
        "requested_start": str(first.date()) if first is not None else None,
        "requested_end": str(last.date()) if last is not None else None,
        "threshold": threshold, "aggregation": "equal weight per date; lift is ratio of date-average rates",
        "row_policy": "finite target and expansion, nonmissing label_end, all three finite forecasts; at least two names per date",
        "tie_policy": "Partial ties use pandas nlargest keep=first; completely tied model/date has missing selection metrics, matching evaluate. Universe rate retains all evaluable dates.",
        "summary": aggregate(["model", "selection"]), "by_year": aggregate(["year", "model", "selection"]),
        "ex_ante_summary": aggregate_ex_ante(["model", "selection"]),
        "ex_ante_by_year": aggregate_ex_ante(["year", "model", "selection"]),
        "ex_ante_policy": {
            "candidates": "Nonmissing label_end, finite rv_past and all three finite forecasts; at least two candidates per date. Future targets are not filtered before ranking.",
            "maturity": "Nonmissing label_end marks a mature prediction row; dates with fewer than two such candidates are excluded.",
            "observed_target": "Both log_expansion and expansion_ratio must be finite after selection.",
            "ranking": "Top10, top50 and ceil(candidate_count/10) use candidate forecasts; partial ties keep first input row. Completely tied model/date is unranked.",
            "counts": "n_selected and target counts sum rows across ranked dates. candidate_rows and universe target counts sum all eligible dates. Counts are not denominators for the date-average fractions.",
            "selection_date_denominator": "mean_selected, coverage_fraction and known_expansion_fraction_of_all_selected average equally over n_selection_dates, including dates with zero observed targets.",
            "conditional_date_denominator": "conditional_expansion_rate_among_observed averages equally over n_observed_target_dates; dates with zero observed selected targets are omitted and counted separately. If none are observed, the conditional rate is null.",
            "universe_date_denominator": "Universe coverage and known-expansion fraction average all n_dates, including unranked dates. Universe conditional expansion rate averages n_universe_observed_target_dates only.",
            "missing_targets": "Known expansion fraction counts only observed expansions over all selected names. Missing targets remain unknown outcomes, not expansion failures; conditional expansion rate uses observed targets only.",
        },
        "limitations": ["Overlapping daily forward windows and cross-sectional dependence; no significance estimate.",
                        "Realized volatility expansion is neither share-price direction nor option profit.",
                        "Selection sizes are diagnostics; do not infer an optimized portfolio."],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--start")
    parser.add_argument("--end")
    parser.add_argument("--threshold", type=float, default=1.5)
    parser.add_argument("--chunksize", type=int, default=200_000)
    args = parser.parse_args()
    output = Path(args.output)
    if output.resolve() == Path(args.predictions).resolve():
        parser.error("Use an output path distinct from the source predictions")
    result = summarize(args.predictions, args.start, args.end, args.threshold, args.chunksize)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"output": str(output), "rows": result["evaluated_complete_rows"], "dates": result["evaluated_dates"]}))


if __name__ == "__main__":
    main()
