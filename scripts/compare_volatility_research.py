"""Compare completed H5/H20 research runs on identical mature date/security rows.

All statistics are descriptive macro averages over dates. Overlapping forward
windows are not independent observations, and the final-year slice is not an
untouched holdout. This script never fetches data or creates synthetic results.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from factor_pipeline.volatility_research import evaluate

MODELS = ["pred_persistence", "pred_price", "pred_full"]
KEYS = ["date", "security"]
PREDICTION_COLUMNS = KEYS + ["label_end", "rv_past", "rv_future", "log_expansion",
                            "expansion_ratio", "fit_cutoff", "max_training_label_end"] + MODELS


def evaluation_bounds(start=None, end=None):
    """Optional inclusive, timezone-free signal-date bounds."""
    result = []
    for name, value in [("evaluation_start", start), ("evaluation_end", end)]:
        if value is None:
            result.append(None)
            continue
        try:
            date = pd.Timestamp(value)
        except (ValueError, TypeError):
            raise ValueError(f"{name} must be a valid date") from None
        if pd.isna(date) or date.tzinfo is not None or date != date.normalize():
            raise ValueError(f"{name} must be a valid timezone-free date without a time")
        result.append(date)
    first, last = result
    if first is not None and last is not None and first > last:
        raise ValueError("evaluation_start must be on or before evaluation_end")
    return first, last


def select_evaluation_dates(frame, first=None, last=None):
    """Select signal dates only; labels may mature after the requested end."""
    if first is None and last is None:
        return frame
    keep = pd.Series(True, index=frame.index)
    if first is not None:
        keep &= frame.date.ge(first)
    if last is not None:
        keep &= frame.date.le(last)
    return frame.loc[keep].copy()


def _eligible_for_comparison(frame):
    return (frame.label_end.notna() & np.isfinite(frame.log_expansion)
            & np.isfinite(frame.expansion_ratio)
            & np.isfinite(frame[MODELS]).all(axis=1))


def _read_prediction_window(path, horizon, first=None, last=None, chunksize=200000):
    """Validate all forecasts while retaining only the requested signal dates.

    Categories include securities outside the window, matching a full CSV read
    followed by filtering. Only date/category sets survive from excluded rows.
    """
    date_columns = ["date", "label_end", "fit_cutoff", "max_training_label_end"]
    counts = {"prediction_rows": 0, "complete_rows": 0, "prediction_dates": 0}
    selected_counts = dict(counts)
    source_dates, selected_dates, securities = set(), set(), set()
    selected_chunks = []
    empty = None
    with pd.read_csv(path, usecols=PREDICTION_COLUMNS, dtype={"security": "category"},
                     parse_dates=date_columns, chunksize=chunksize) as reader:
        for chunk in reader:
            # A chunk containing only immature labels otherwise has an object
            # label_end column even when other chunks contain parsed datetimes.
            for name in date_columns:
                chunk[name] = pd.to_datetime(chunk[name])
            if not chunk.max_training_label_end.lt(chunk.fit_cutoff).all():
                raise ValueError(f"H{horizon} training label maturity violation")
            if not chunk.fit_cutoff.le(chunk.date).all():
                raise ValueError(f"H{horizon} prediction precedes fit")
            counts["prediction_rows"] += len(chunk)
            counts["complete_rows"] += int(_eligible_for_comparison(chunk).sum())
            source_dates.update(chunk.date.dropna().unique())
            securities.update(chunk.security.cat.categories)
            if empty is None:
                empty = chunk.iloc[:0].copy()
            selected = select_evaluation_dates(chunk, first, last)
            if not selected.empty:
                selected_counts["prediction_rows"] += len(selected)
                selected_counts["complete_rows"] += int(_eligible_for_comparison(selected).sum())
                selected_dates.update(selected.date.dropna().unique())
                selected_chunks.append(selected)
            del chunk, selected
    # read_csv creates sorted string categories; harmonize before concatenation
    # so disjoint chunk vocabularies cannot inflate security into an object column.
    categories = pd.CategoricalDtype(sorted(securities))
    for chunk in selected_chunks:
        chunk["security"] = chunk.security.astype(categories)
    if selected_chunks:
        frame = pd.concat(selected_chunks)
    else:
        frame = empty if empty is not None else pd.DataFrame(columns=PREDICTION_COLUMNS)
        frame["security"] = pd.Categorical([], dtype=categories)
    counts["prediction_dates"] = len(source_dates)
    selected_counts["prediction_dates"] = len(selected_dates)
    return frame, counts, selected_counts


def align_predictions(frames):
    """Require every model and both horizons to share each evaluated row."""
    common = None
    for frame in frames.values():
        if frame.duplicated(KEYS).any():
            raise ValueError("Duplicate date/security predictions")
        keys = pd.MultiIndex.from_frame(frame.loc[_eligible_for_comparison(frame), KEYS])
        common = keys if common is None else common.intersection(keys, sort=False)
    if common is None or not len(common):
        raise ValueError("No common complete prediction rows across horizons")
    # A date needs at least two names for the cross-sectional metrics.
    counts = pd.Series(common.get_level_values("date")).value_counts()
    common = common[common.get_level_values("date").isin(counts.index[counts.ge(2)])]
    if not len(common):
        raise ValueError("No shared dates have two complete securities")
    return {
        horizon: frame.loc[pd.MultiIndex.from_frame(frame[KEYS]).isin(common)].sort_values(KEYS).reset_index(drop=True)
        for horizon, frame in frames.items()
    }


def summarize_metrics(metrics, group_columns):
    """MAE deltas are model minus baseline; negative means lower error.

    Lift is the ratio of date-average top-decile event rate to date-average
    universe event rate, rather than an average of daily ratios.
    """
    metrics = metrics.copy()
    summary = metrics.groupby(group_columns + ["model"], dropna=False).agg(
        n_dates=("date", "nunique"), evaluated_rows=("n", "sum"),
        mean_names_per_date=("n", "mean"), log_mae=("log_mae", "mean"),
        rank_ic=("rank_ic", "mean"),
        top_decile_expansion_rate=("top_decile_expansion_rate", "mean"),
        universe_expansion_rate=("universe_expansion_rate", "mean"),
    ).reset_index()
    baseline = summary.pivot(index=group_columns, columns="model", values="log_mae")
    for model, suffix in [("pred_persistence", "persistence"), ("pred_price", "price")]:
        ref = baseline[model].rename("baseline").reset_index()
        summary = summary.merge(ref, on=group_columns, how="left", validate="many_to_one")
        summary["log_mae_delta_vs_" + suffix] = summary.log_mae - summary.baseline
        summary["log_mae_reduction_vs_" + suffix] = 1 - summary.log_mae / summary.baseline.where(summary.baseline.ne(0))
        summary = summary.drop(columns="baseline")
    summary["top_decile_lift"] = summary.top_decile_expansion_rate / summary.universe_expansion_rate.where(summary.universe_expansion_rate.gt(0))
    summary["top_decile_excess_rate"] = summary.top_decile_expansion_rate - summary.universe_expansion_rate
    return summary


def prediction_coverage(frame, metadata, horizon):
    """OOS audit only; eventual termination metadata never enters a model."""
    from factor_pipeline.panel import delisting_dates
    events = delisting_dates(metadata, metadata.ticker.tolist())
    audit = pd.DataFrame({
        "year": frame.date.dt.year,
        "termination_status": np.where(frame.security.map(events).notna(),
                                       "confirmed_termination", "no_confirmed_termination"),
        "eligible_rows": 1,
        "labeled_rows": np.isfinite(frame.log_expansion).astype(int),
        "mature_rows": frame.label_end.notna().astype(int),
        "immature_rows": frame.label_end.isna().astype(int),
        "mature_missing_future": (frame.label_end.notna() & ~np.isfinite(frame.rv_future)).astype(int),
        "missing_past": (~np.isfinite(frame.rv_past)).astype(int),
    })
    result = audit.groupby(["year", "termination_status"]).sum().reset_index()
    result.insert(0, "horizon", horizon)
    result.insert(1, "audit_scope", "out_of_sample_prediction_sessions")
    result["mature_missing_future_rate"] = result.mature_missing_future / result.mature_rows.where(result.mature_rows.gt(0))
    return result


def calendar_audit(input_dir):
    """Use an exchange calendar if installed; never substitute business days."""
    dates = pd.DatetimeIndex(pd.to_datetime(pd.read_csv(Path(input_dir) / "dates.csv").date))
    pipeline_path = Path(input_dir) / "pipeline_summary.json"
    params = json.loads(pipeline_path.read_text()).get("params", {}) if pipeline_path.exists() else {}
    first = pd.Timestamp(params.get("start", dates.min()))
    last = pd.Timestamp(params.get("end", dates.max()))
    result = {"requested_start": str(first.date()), "requested_end": str(last.date()),
              "observed_sessions": len(dates), "first_session": str(dates.min().date()),
              "last_session": str(dates.max().date()), "duplicate_sessions": int(dates.duplicated().sum())}
    try:
        import exchange_calendars as xcals
    except ImportError:
        return result | {"status": "not_verified_no_exchange_calendar_installed",
                         "limitation": "Bars alone cannot reveal sessions missing for every security."}
    calendar = xcals.get_calendar("NASDAQ", start=first, end=last)
    # A requested boundary can be a holiday/weekend outside the constructed
    # calendar's first/last session. Filtering avoids sessions_in_range's
    # DateOutOfBounds validation while retaining both requested bounds.
    sessions = calendar.sessions.tz_localize(None)
    expected = sessions[(sessions >= first) & (sessions <= last)]
    missing = expected.difference(dates)
    extra = dates.difference(expected)
    return result | {"status": "verified" if not len(missing) and not len(extra) else "calendar_mismatch",
                     "calendar": f"NASDAQ alias resolved to {calendar.name} (exchange_calendars regular-session calendar)",
                     "expected_sessions": len(expected),
                     "missing_sessions": [str(d.date()) for d in missing],
                     "unexpected_sessions": [str(d.date()) for d in extra]}


def _plot_summary(summary, output, threshold=1.5):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    colors = {"pred_persistence": "#9ba9b3", "pred_price": "#3c83c3", "pred_full": "#de8233"}
    names = {"pred_persistence": "Persistence", "pred_price": "Price", "pred_full": "Price + fundamentals"}
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4))
    for ax, metric, title in zip(axes, ["log_mae", "rank_ic", "top_decile_expansion_rate"],
                                 ["Log MAE (lower is better)", "Daily rank IC", f"Top-decile {threshold:g}x expansion rate"]):
        models = MODELS if metric == "log_mae" else MODELS[1:]
        width = .22 if len(models) == 3 else .3
        for idx, model in enumerate(models):
            values = summary.loc[summary.model.eq(model)].set_index("horizon")[metric]
            x = np.arange(2) + (idx - (len(models) - 1) / 2) * width
            bars = ax.bar(x, [values.loc[5], values.loc[20]], width=width,
                          color=colors[model], label=names[model])
            ax.bar_label(bars, fmt=(lambda value: f"{value:.1%}") if metric == "top_decile_expansion_rate" else "%.3f",
                         padding=3, fontsize=9)
        ax.set_xticks([0, 1], ["5 sessions", "20 sessions"])
        ax.set_title(title, loc="left", fontsize=11, pad=12)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e8ebee", zorder=0)
        ax.set_axisbelow(True)
        ax.margins(y=.22)
    axes[2].yaxis.set_major_formatter(PercentFormatter(1))
    for pos, horizon in enumerate([5, 20]):
        baseline = summary.loc[summary.horizon.eq(horizon), "universe_expansion_rate"].iloc[0]
        axes[2].plot([pos - .38, pos + .38], [baseline, baseline], color="#555", linestyle="--", linewidth=1.5,
                     label="Universe rate" if pos == 0 else None)
    fig.suptitle("WRDS volatility expansion: identical mature date/security observations", x=.06, ha="left", fontsize=14)
    handles, labels = axes[0].get_legend_handles_labels()
    handle, label = axes[2].get_legend_handles_labels()
    universe_handle = handle[label.index("Universe rate")]
    fig.legend(handles + [universe_handle], labels + ["Universe rate"], loc="lower center", ncol=4, frameon=False)
    fig.text(.06, .10, "Date-weighted descriptive averages. Overlapping labels; no significance or option-return claim.", fontsize=9, color="#555")
    fig.tight_layout(rect=[0, .15, 1, .92])
    fig.savefig(output, dpi=180, facecolor="white")
    plt.close(fig)


def run(h5_dir, h20_dir, input_dir, output_dir, evaluation_start=None, evaluation_end=None):
    first, last = evaluation_bounds(evaluation_start, evaluation_end)
    filtered = first is not None or last is not None
    folders = {5: Path(h5_dir), 20: Path(h20_dir)}
    out = Path(output_dir)
    if out.resolve() in {p.resolve() for p in folders.values()} | {Path(input_dir).resolve()}:
        raise ValueError("Use a separate comparison output directory")
    manifests = {h: json.loads((p / "experiment_manifest.json").read_text()) for h, p in folders.items()}
    for h, manifest in manifests.items():
        if manifest["horizon"] != h or manifest["source"] != "compustat_wrds":
            raise ValueError("Expected completed Compustat WRDS H5 and H20 runs")
    settings = ["as_of", "lookback", "alpha", "min_coverage", "min_train_sessions", "test_sessions", "expansion_threshold"]
    for setting in settings:
        if manifests[5][setting] != manifests[20][setting]:
            raise ValueError(f"Comparison settings differ: {setting}")
    threshold = manifests[5]["expansion_threshold"]
    frames, audits, counts, evaluation_counts, source_audits = {}, [], {}, {}, []
    metadata = pd.read_csv(Path(input_dir) / "tickers.csv", dtype={"ticker": str})
    for horizon, folder in folders.items():
        print(f"Loading H{horizon} predictions", flush=True)
        frame, counts[horizon], evaluation_counts[horizon] = _read_prediction_window(
            folder / "walk_forward_predictions.csv", horizon, first, last)
        if frame.empty:
            raise ValueError(f"H{horizon} has no predictions in the requested evaluation window")
        audits.append(prediction_coverage(frame, metadata, horizon))
        coverage_path = folder / "label_coverage_by_year_termination.csv"
        if coverage_path.exists():
            coverage = pd.read_csv(coverage_path)
            coverage.insert(0, "horizon", horizon)
            coverage.insert(1, "audit_scope", "all_eligible_sessions")
            coverage["mature_missing_future_rate"] = coverage.mature_missing_future / coverage.mature_rows.where(coverage.mature_rows.gt(0))
            # Annual source counts cannot be cropped exactly at arbitrary
            # signal dates. Keep these separate when evaluating a date slice.
            (source_audits if filtered else audits).append(coverage)
        frames[horizon] = frame
    original_metrics = []
    for horizon, folder in folders.items():
        metric = pd.read_csv(folder / "metrics_by_date.csv", parse_dates=["date"])
        metric = select_evaluation_dates(metric, first, last)
        if metric.empty:
            raise ValueError(f"H{horizon} has no evaluable metrics in the requested evaluation window")
        metric.insert(0, "horizon", horizon)
        original_metrics.append(metric)
    original = pd.concat(original_metrics, ignore_index=True)
    print("Aligning shared complete observations", flush=True)
    aligned = align_predictions(frames)
    del frames
    common_rows = len(aligned[5])
    if not aligned[5][KEYS].astype({"security": str}).equals(aligned[20][KEYS].astype({"security": str})):
        raise AssertionError("Aligned keys differ")
    common_start, common_end = aligned[5].date.min(), aligned[5].date.max()
    results = []
    for horizon, frame in aligned.items():
        print(f"Evaluating H{horizon}: {len(frame):,} shared rows", flush=True)
        metric = evaluate(frame, threshold)
        metric.insert(0, "horizon", horizon)
        results.append(metric)
    del aligned
    daily = pd.concat(results, ignore_index=True)
    summary = summarize_metrics(daily, ["horizon"])
    yearly = summarize_metrics(daily.assign(year=daily.date.dt.year), ["horizon", "year"])
    last_year_start = common_end - pd.DateOffset(years=1)
    last_year = summarize_metrics(daily.loc[daily.date.gt(last_year_start)], ["horizon"])
    out.mkdir(parents=True, exist_ok=True)
    daily.to_csv(out / "common_metrics_by_date.csv", index=False)
    summary.to_csv(out / "common_metrics_summary.csv", index=False)
    yearly.to_csv(out / "common_metrics_by_year.csv", index=False)
    last_year.to_csv(out / "common_metrics_last_12_months.csv", index=False)
    summarize_metrics(original, ["horizon"]).to_csv(out / "original_horizon_metrics_summary.csv", index=False)
    pd.concat(audits, ignore_index=True).to_csv(out / "label_coverage_audit.csv", index=False)
    if source_audits:
        pd.concat(source_audits, ignore_index=True).to_csv(out / "source_label_coverage_audit.csv", index=False)
    _plot_summary(summary, out / "comparison.png", threshold)
    report = {
        "status": "COMPLETE_DESCRIPTIVE_COMPARISON", "source": "compustat_wrds",
        "settings": {s: manifests[5][s] for s in settings},
        "inputs": {str(h): str(p.resolve()) for h, p in folders.items()},
        "original_counts": counts, "evaluation_counts": evaluation_counts,
        "evaluation_window": {
            "requested_start_inclusive": str(first.date()) if first is not None else None,
            "requested_end_inclusive": str(last.date()) if last is not None else None,
            "date_field": "prediction signal date, not future label endpoint",
            "label_maturity": "Labels may end after evaluation_end, but must be complete in the source run.",
            "model_fitting": "Unchanged source walk-forward forecasts; no refitting or training truncation here.",
            "source_coverage_file": "source_label_coverage_audit.csv" if source_audits else None,
        },
        "shared_complete_rows": common_rows,
        "shared_first_date": str(common_start.date()), "shared_last_date": str(common_end.date()),
        "shared_dates": int(daily.date.nunique()),
        "last_12_months_start_exclusive": str(last_year_start.date()),
        "aggregation": "equal weight per date; lift = ratio of macro-average event rates",
        "mae_delta_sign": "model MAE minus baseline MAE; negative is improvement",
        "calendar_audit": calendar_audit(input_dir),
        "limitations": [
            "H5 and H20 predict different future windows despite identical evaluation rows.",
            "Overlapping daily labels; no IID test, confidence interval, or statistical-significance claim.",
            "Last-12-month slice is descriptive, not an untouched final holdout.",
            "Selecting an evaluation date range does not establish an untouched holdout; expanding refits may use earlier matured labels from that range.",
            "Eventual termination status is used only for retrospective missing-label audit, never selection or features.",
            "Complete-case intersection excludes missing future windows and does not resolve missingness bias.",
            "Compustat standardized history can be restated; not vintage point-in-time data.",
            "No option prices, transaction costs, or option-strategy profitability evaluated.",
        ],
    }
    (out / "comparison_manifest.json").write_text(json.dumps(report, indent=2))
    print(summary.to_string(index=False), flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--h5-dir", required=True)
    parser.add_argument("--h20-dir", required=True)
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--evaluation-start", help="Inclusive prediction signal date (YYYY-MM-DD); does not change model fitting")
    parser.add_argument("--evaluation-end", help="Inclusive prediction signal date (YYYY-MM-DD); complete labels may end later")
    print(json.dumps(run(**vars(parser.parse_args())), indent=2))
