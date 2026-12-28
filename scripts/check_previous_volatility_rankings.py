"""Follow the prespecified 2024-12-31 rankings into the new source snapshot.

Selections and forecasts come only from the preserved, hash-verified rankings.
Observed outcomes use the existing volatility target and delisting rules. This
is one historical example, not a new strategy test or a current recommendation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from factor_pipeline.panel import delisting_dates
from factor_pipeline.volatility_research import volatility_targets


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _selected_rankings(baseline, registration, lookback):
    signal = pd.Timestamp(registration["signal_date"])
    selected, manifests = {}, {}
    for horizon in (5, 20):
        path = baseline / f"h{horizon}/latest_research_ranking.csv"
        if _sha256(path) != registration["ranking_sha256"].get(str(horizon)):
            raise ValueError(f"Preserved H{horizon} ranking hash differs from its preregistered value")
        manifest = json.loads((baseline / f"h{horizon}/experiment_manifest.json").read_text())
        if (manifest.get("horizon") != horizon or manifest.get("lookback") != lookback
                or pd.Timestamp(manifest.get("as_of")) != signal):
            raise ValueError("Preserved experiment manifest disagrees with the registered horizon/date/lookback")
        rows = pd.read_csv(path, nrows=10, dtype={"security": str, "symbol": str})
        required = {"date", "security", "rv_past", "pred_log_expansion", "pred_geometric_expansion", "pred_geometric_rv"}
        if not required.issubset(rows) or len(rows) != 10:
            raise ValueError("The registered top-ten ranking is incomplete")
        if (rows.security.isna().any() or rows.security.duplicated().any()
                or not pd.to_datetime(rows.date).eq(signal).all()):
            raise ValueError("Preserved top-ten rows have invalid identifiers or signal dates")
        numeric = rows[list(required - {"date", "security"})].apply(pd.to_numeric, errors="raise")
        if not np.isfinite(numeric.to_numpy()).all() or not rows.pred_log_expansion.is_monotonic_decreasing:
            raise ValueError("Preserved ranking has invalid forecasts or is not in descending forecast order")
        selected[horizon], manifests[horizon] = rows, manifest
    return signal, selected, manifests


def _project_prices(path, dates, securities):
    """Read only selected securities/window; keep missing sessions as NaN."""
    close = pd.DataFrame(np.nan, index=dates, columns=securities)
    query = (ds.field("ticker").isin(securities)
             & (ds.field("date") >= dates.min().to_datetime64())
             & (ds.field("date") <= dates.max().to_datetime64()))
    scanner = ds.dataset(path, format="parquet").scanner(
        columns=["date", "ticker", "adj_close", "source"], filter=query,
        batch_size=4096, batch_readahead=1, fragment_readahead=1, use_threads=False)
    seen, read_rows = set(), 0
    for batch in scanner.to_batches():
        frame = batch.to_pandas()
        if not frame.source.eq("compustat_wrds").all():
            raise ValueError("Selected price rows are not Compustat WRDS data")
        frame["date"] = pd.to_datetime(frame.date)
        if not frame.date.isin(dates).all():
            raise ValueError("Selected bars contain dates outside the saved session grid")
        for row in frame.itertuples(index=False):
            key = (row.date, row.ticker)
            if key in seen:
                raise ValueError("Duplicate selected security/date prices")
            seen.add(key)
            close.at[row.date, row.ticker] = row.adj_close
        read_rows += len(frame)
    return close, read_rows


def run(input_dir, baseline_report_dir, provenance, output_dir):
    root, baseline, out = map(Path, (input_dir, baseline_report_dir, output_dir))
    provenance_data = json.loads(Path(provenance).read_text())
    registration = provenance_data["previous_rank_followthrough"]
    parameters = provenance_data["parameters"]
    lookback, threshold = int(parameters["lookback"]), float(parameters["expansion_threshold"])
    signal, selections, manifests = _selected_rankings(baseline, registration, lookback)
    source_summary = json.loads((root / "pipeline_summary.json").read_text())
    if source_summary.get("data_policy", {}).get("source") != "compustat_wrds":
        raise ValueError("New inputs lack Compustat WRDS provenance")
    for manifest in manifests.values():
        if manifest.get("expansion_threshold") != threshold:
            raise ValueError("Old and registered expansion thresholds disagree")
    dates = pd.DatetimeIndex(pd.to_datetime(pd.read_csv(root / "dates.csv").date), name="date")
    if dates.has_duplicates or dates.hasnans or not dates.is_monotonic_increasing or signal not in dates:
        raise ValueError("Invalid source session grid or missing registered signal date")
    position = dates.get_loc(signal)
    securities = sorted(set().union(*(set(frame.security) for frame in selections.values())))
    window = dates[max(0, position - lookback): min(len(dates), position + 21)]
    close, read_rows = _project_prices(root / "daily_bars.parquet", window, securities)
    metadata = pd.read_csv(root / "tickers.csv", dtype={"ticker": str})
    metadata_ids = set(metadata.ticker)
    events = delisting_dates(metadata, securities)
    for security, event in events.dropna().items():
        close.loc[close.index >= event, security] = np.nan
    rows = []
    for horizon, selected in selections.items():
        labels = volatility_targets(close, horizon=horizon, lookback=lookback)
        mature = position + horizon < len(dates)
        end = dates[position + horizon] if mature else pd.NaT
        for rank, old in enumerate(selected.itertuples(index=False), 1):
            actual = {name: float(values.at[signal, old.security]) for name, values in labels.items()}
            future_observed = bool(np.isfinite(actual["rv_future"]))
            past_observed = bool(np.isfinite(actual["rv_past"]))
            observed = bool(np.isfinite(actual["expansion_ratio"]))
            reasons = []
            if not mature:
                reasons.append("future_window_immature")
            event = events.at[old.security]
            crosses_event = bool(pd.notna(event) and mature and event <= end and event > signal)
            if crosses_event:
                reasons.append("confirmed_termination_in_future_window")
            if not past_observed:
                reasons.append("incomplete_or_invalid_past_prices")
            if mature and not future_observed and not crosses_event:
                reasons.append("incomplete_or_invalid_future_prices")
            in_metadata = bool(old.security in metadata_ids)
            if not in_metadata:
                reasons.append("security_absent_from_new_metadata")
            rows.append(dict(
                horizon=horizon, original_rank=rank, signal_date=str(signal.date()),
                label_end=str(end.date()) if mature else None,
                security=old.security, old_symbol=getattr(old, "symbol", None),
                old_rv_past=float(old.rv_past), old_pred_log_expansion=float(old.pred_log_expansion),
                old_pred_geometric_expansion=float(old.pred_geometric_expansion),
                old_pred_geometric_rv=float(old.pred_geometric_rv),
                new_snapshot_rv_past=actual["rv_past"], actual_rv_future=actual["rv_future"],
                actual_log_expansion=actual["log_expansion"], actual_expansion_ratio=actual["expansion_ratio"],
                actual_expansion_vs_old_past=(max(actual["rv_future"], .01) / max(float(old.rv_past), .01)
                                               if future_observed else np.nan),
                past_rv_snapshot_changed=(not np.isclose(old.rv_past, actual["rv_past"], rtol=1e-10, atol=1e-12)
                                         if past_observed else None),
                future_window_mature=mature, past_volatility_observed=past_observed,
                future_volatility_observed=future_observed, expansion_observed=observed,
                expanded_at_threshold=(actual["expansion_ratio"] >= threshold if observed else None),
                security_in_new_metadata=in_metadata, termination_in_future_window=crosses_event,
                new_snapshot_delisted_date=str(event.date()) if pd.notna(event) else None,
                missing_reason=";".join(reasons),
            ))
    frame = pd.DataFrame(rows)
    summaries = []
    for horizon, group in frame.groupby("horizon", sort=True):
        observed = group.loc[group.expansion_observed]
        count = len(observed)
        expanded = int(observed.expanded_at_threshold.sum()) if count else 0
        summaries.append(dict(horizon=int(horizon), selected_count=len(group), observed_outcome_count=count,
            missing_outcome_count=len(group) - count, known_expansion_events=expanded,
            observed_only_expansion_rate=expanded / count if count else None,
            known_events_per_all_selected=expanded / len(group),
            median_observed_expansion=float(observed.actual_expansion_ratio.median()) if count else None,
            snapshot_changed_past_rv_count=int(group.past_rv_snapshot_changed.fillna(False).sum())))
    report = dict(status="COMPLETE_PREVIOUS_RANK_FOLLOWTHROUGH", signal_date=str(signal.date()),
        selection="First ten rows of each preserved hash-verified ranking; original order and predictions retained",
        lookback=lookback, expansion_threshold=threshold,
        registered_ranking_sha256=registration["ranking_sha256"],
        new_source_directory=str(root.resolve()), new_source_summary_sha256=_sha256(root / "pipeline_summary.json"),
        selected_price_rows_read=read_rows, selected_unique_securities=len(securities),
        source_window_start=str(window.min().date()), source_window_end=str(window.max().date()),
        volatility_definition="Existing volatility_targets: annualized RMS log returns, complete session windows, 1% floors for the expansion ratio; prices on/after confirmed termination are missing",
        summary=summaries,
        limitations=[
            "Descriptive followthrough of a single previously reported signal date; no new selection, fitting, tuning, or statistical significance claim.",
            "Actual outcomes use the refreshed source snapshot, which may revise historical prices, split adjustments, identifiers, or delisting metadata.",
            "Past-RV snapshot differences are disclosed. actual_expansion_ratio uses the refreshed past RV; actual_expansion_vs_old_past instead keeps the originally reported denominator.",
            "Unobserved outcomes remain missing, not failed expansion events; observed-only rates and known events per all selected have different denominators.",
            "Volatility expansion is neither price appreciation nor trading profit; no option price, transaction cost, or executable strategy is evaluated.",
        ])
    out.mkdir(parents=True, exist_ok=True)
    for path in (out / "previous_rank_followthrough.csv", out / "previous_rank_followthrough.json"):
        if path.resolve().is_relative_to(baseline.resolve()):
            raise ValueError("Followthrough outputs must not overwrite preserved baseline artifacts")
    temporary_csv = out / "previous_rank_followthrough.csv.tmp"
    frame.to_csv(temporary_csv, index=False)
    temporary_csv.replace(out / "previous_rank_followthrough.csv")
    temporary_json = out / "previous_rank_followthrough.json.tmp"
    temporary_json.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    temporary_json.replace(out / "previous_rank_followthrough.json")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--baseline-report-dir", default="reports/volatility")
    parser.add_argument("--provenance", default="reports/volatility_2025_2026/run_provenance.json")
    parser.add_argument("--output-dir", default="reports/volatility_2025_2026/interpretation")
    result = run(**vars(parser.parse_args()))
    print(json.dumps({"status": result["status"], "summary": result["summary"]}, indent=2))
