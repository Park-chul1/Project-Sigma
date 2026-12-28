"""Audit local WRDS inputs and compare source snapshots without fetching data.

Prices are scanned in projected Arrow batches and compared with a sorted merge.
Financial revisions are matched by security/report date using a temporary SQLite
index, so neither full price panels nor full financial value tables are retained.
The optional calendar check requires exchange_calendars; absence is reported as
unverified, never replaced with an ordinary weekday calendar.
"""
from __future__ import annotations

import argparse
from collections import Counter
import gc
import hashlib
import json
from pathlib import Path
import resource
import sqlite3
import sys
import tempfile

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.compare_volatility_research import calendar_audit

REQUIRED = ("pipeline_summary.json", "tickers.csv", "dates.csv", "daily_bars.parquet",
            "nasdaq_membership.parquet", "financials_ttm.parquet")
PRICE_FIELDS = ("adj_close", "raw_close", "volume", "market_cap")
QUALITY_FIELDS = PRICE_FIELDS + ("raw_volume",)
FINANCIAL_NUMERIC = (
    "assets", "current_assets", "liabilities", "current_liabilities", "equity", "debt", "cash",
    "revenues", "cost_of_revenue", "gross_profit", "operating_income", "net_income",
    "operating_cash_flow", "capex", "free_cash_flow", "shares_basic", "shares_diluted",
    "basic_eps", "diluted_eps", "fiscal_year",
)
FINANCIAL_TEXT = ("available_date", "availability_source", "fiscal_period")
RTOL, ATOL = 1e-10, 1e-12


def _frames(path, columns, batch_size):
    parquet = pq.ParquetFile(path)
    absent = set(columns) - set(parquet.schema.names)
    if absent:
        raise ValueError(f"{path.name} is missing columns: {sorted(absent)}")
    for batch in parquet.iter_batches(batch_size=batch_size, columns=list(columns), use_threads=False):
        frame = batch.to_pandas()
        yield frame
        del frame, batch
        gc.collect()
        pa.default_memory_pool().release_unused()


def _header(root):
    missing = [name for name in REQUIRED if not (root / name).is_file()]
    if missing:
        raise ValueError(f"Incomplete WRDS inputs in {root}: {missing}")
    summary = json.loads((root / "pipeline_summary.json").read_text())
    if summary.get("data_policy", {}).get("source") != "compustat_wrds":
        raise ValueError("Expected Compustat WRDS source provenance")
    metadata = pd.read_csv(root / "tickers.csv", dtype={"ticker": str, "gvkey": str, "iid": str})
    dates = pd.DatetimeIndex(pd.to_datetime(pd.read_csv(root / "dates.csv").date))
    if metadata.ticker.isna().any() or metadata.ticker.duplicated().any():
        raise ValueError("Metadata security identifiers must be nonmissing and unique")
    if not len(dates) or dates.hasnans or not dates.is_unique or not dates.is_monotonic_increasing:
        raise ValueError("dates.csv must contain a nonempty, unique increasing session axis")
    return summary, metadata, dates


def _number(series):
    return pd.to_numeric(series, errors="coerce").to_numpy(dtype=float, na_value=np.nan)


def _reconstructed_ids(frame):
    return frame.gvkey.astype("string").str.zfill(6) + "_" + frame.iid.astype("string").str.zfill(2)


def _financial_quality(root, ids, end, summary, batch_size):
    source_name = "financials_flat.parquet" if (root / "financials_flat.parquet").exists() else "financials_ttm.parquet"
    columns = ("ticker", "end_date", "available_date", "availability_source")
    seen, companies, securities = set(), set(), set()
    company_periods = set()
    counts, provenance = Counter(), Counter()
    rows = duplicates = early = late = missing_dates = unknown_ids = 0
    report_first = available_first = pd.Timestamp.max
    report_last = available_last = pd.Timestamp.min
    id_set = set(ids)
    for frame in _frames(root / source_name, columns, batch_size):
        rows += len(frame)
        periods, available = pd.to_datetime(frame.end_date), pd.to_datetime(frame.available_date)
        missing_dates += int((periods.isna() | available.isna()).sum())
        early += int(available.lt(periods).sum())
        late += int(available.gt(end).sum())
        unknown_ids += int((~frame.ticker.isin(ids)).sum())
        if periods.notna().any():
            report_first, report_last = min(report_first, periods.min()), max(report_last, periods.max())
        if available.notna().any():
            available_first, available_last = min(available_first, available.min()), max(available_last, available.max())
        for ticker, period in zip(frame.ticker, periods):
            ticker = str(ticker)
            key = (ticker, period.value)
            duplicates += key in seen
            seen.add(key)
            company = ticker.split("_")[0]
            companies.add(company)
            company_periods.add((company, period.value))
            securities.add(ticker)
            counts[ticker] += 1
        provenance.update(frame.availability_source.fillna("<missing>").astype(str))
    company_period_count = len(company_periods)
    del seen, company_periods  # Release indexes before the TTM scan and comparisons.
    ttm_rows = ttm_duplicates = ttm_unknown_ids = ttm_bad_dates = invalid_windows = 0
    ttm_keys, basis = set(), Counter()
    schema = pq.ParquetFile(root / "financials_ttm.parquet").schema.names
    audit_columns = [name for name in ("ttm_window_valid", "ttm_continuity_basis") if name in schema]
    for frame in _frames(root / "financials_ttm.parquet", ["ticker", "end_date", "available_date"] + audit_columns, batch_size):
        ttm_rows += len(frame)
        periods, available = pd.to_datetime(frame.end_date), pd.to_datetime(frame.available_date)
        ttm_unknown_ids += int((~frame.ticker.isin(ids)).sum())
        ttm_bad_dates += int((periods.isna() | available.isna() | available.lt(periods) | available.gt(end)).sum())
        for ticker, period in zip(frame.ticker, periods):
            key = (str(ticker), period.value)
            ttm_duplicates += key in ttm_keys
            ttm_keys.add(key)
        if "ttm_window_valid" in frame:
            invalid_windows += int((~frame.ttm_window_valid.fillna(False).astype(bool)).sum())
        if "ttm_continuity_basis" in frame:
            basis.update(frame.ttm_continuity_basis.fillna("<missing>").astype(str))
    return {
        "report_mapping_source": source_name, "report_rows": rows, "ttm_rows": ttm_rows,
        "securities_with_reports": len(securities), "companies_with_reports": len(companies),
        "unique_company_report_periods": company_period_count,
        "metadata_security_coverage_fraction": len(securities & id_set) / len(ids),
        "metadata_securities_without_reports": len(id_set - securities),
        "financial_rows_with_unknown_ids": unknown_ids,
        "ttm_rows_with_unknown_ids": ttm_unknown_ids, "ttm_rows_with_invalid_dates": ttm_bad_dates,
        "duplicate_security_report_periods": int(duplicates), "ttm_duplicate_security_report_periods": int(ttm_duplicates),
        "reports_per_security_min": min(counts.values(), default=0), "reports_per_security_max": max(counts.values(), default=0),
        "report_period_first": str(report_first.date()) if report_first != pd.Timestamp.max else None,
        "report_period_last": str(report_last.date()) if report_last != pd.Timestamp.min else None,
        "available_first": str(available_first.date()) if available_first != pd.Timestamp.max else None,
        "available_last": str(available_last.date()) if available_last != pd.Timestamp.min else None,
        "missing_report_or_available_dates": missing_dates,
        "availability_before_report_end_rows": early, "availability_after_requested_end_rows": late,
        "availability_provenance": dict(provenance),
        "strict_ttm_audit": summary.get("financial_processing", {}).get("ttm_continuity_audit", {}),
        "strict_ttm_invalid_rows_recounted": invalid_windows if "ttm_window_valid" in schema else None,
        "strict_ttm_basis_counts_recounted": dict(basis),
        "ambiguous_period_policy": summary.get("financial_processing", {}).get("ambiguity", {}),
    }


def audit_sources(root, batch_size=16384):
    root = Path(root)
    summary, metadata, dates = _header(root)
    ids = pd.Index(metadata.ticker)
    membership = pd.read_parquet(root / "nasdaq_membership.parquet", columns=["ticker", "gvkey", "iid", "source"])
    # A bit per observed session/security cell would be smaller; this byte mask
    # is still only about 20 MB for the complete 2019–2026 NASDAQ panel.
    if len(dates) * len(ids) > 256 * 1024**2:
        raise ValueError("Session/security duplicate index would exceed the audit memory allowance")
    seen = np.zeros(len(dates) * len(ids), dtype=bool)
    observed_ids = np.zeros(len(ids), dtype=bool)
    date_counts = np.zeros(len(dates), dtype=np.int64)
    stats = {field: {"missing_or_nonfinite": 0, "nonpositive_finite": 0} for field in QUALITY_FIELDS}
    rows = duplicates = unknown_ids = unknown_dates = bad_keys = bad_source = usable_rows = 0
    for frame in _frames(root / "daily_bars.parquet", ["date", "ticker", "gvkey", "iid", "source"] + list(QUALITY_FIELDS), batch_size):
        rows += len(frame)
        di, ni = dates.get_indexer(pd.to_datetime(frame.date)), ids.get_indexer(frame.ticker)
        unknown_dates += int((di < 0).sum())
        unknown_ids += int((ni < 0).sum())
        valid = (di >= 0) & (ni >= 0)
        keys, counts = np.unique(di[valid] * len(ids) + ni[valid], return_counts=True)
        duplicates += int((counts - 1).sum() + seen[keys].sum())
        seen[keys] = True
        observed_ids[ni[valid]] = True
        date_counts += np.bincount(di[valid], minlength=len(dates))
        bad_keys += int((~frame.ticker.astype("string").eq(_reconstructed_ids(frame)).fillna(False)).sum())
        bad_source += int((~frame.source.eq("compustat_wrds").fillna(False)).sum())
        usable = np.ones(len(frame), dtype=bool)
        for field in QUALITY_FIELDS:
            values = _number(frame[field])
            finite = np.isfinite(values)
            stats[field]["missing_or_nonfinite"] += int((~finite).sum())
            stats[field]["nonpositive_finite"] += int((finite & (values <= 0)).sum())
            if field in ("adj_close", "volume", "market_cap"):
                usable &= finite & (values > 0)
        usable_rows += int(usable.sum())
    del seen
    for values in stats.values():
        values["invalid_for_positive_value_filter"] = values["missing_or_nonfinite"] + values["nonpositive_finite"]
        for key in ("missing_or_nonfinite", "nonpositive_finite", "invalid_for_positive_value_filter"):
            values[key + "_fraction"] = values[key] / rows if rows else None
    per_date = pd.DataFrame({"date": dates, "rows": date_counts})
    yearly = per_date.assign(year=per_date.date.dt.year).groupby("year").agg(rows=("rows", "sum"), sessions=("date", "size")).reset_index()
    end = pd.Timestamp(summary.get("params", {}).get("end", dates.max()))
    financials = _financial_quality(root, ids, end, summary, batch_size)
    errors = []
    structural = {"duplicate_date_security_rows": duplicates, "unknown_security_rows": unknown_ids,
                  "unknown_date_rows": unknown_dates, "bar_key_mismatches": bad_keys, "invalid_bar_source_rows": bad_source,
                  "metadata_key_mismatches": int((~metadata.ticker.astype("string").eq(_reconstructed_ids(metadata)).fillna(False)).sum()),
                  "membership_key_mismatches": int((~membership.ticker.astype("string").eq(_reconstructed_ids(membership)).fillna(False)).sum()),
                  "membership_invalid_source_rows": int((~membership.source.eq("compustat_wrds").fillna(False)).sum()),
                  "membership_ids_missing_from_metadata": len(set(membership.ticker) - set(ids)),
                  "metadata_ids_missing_from_membership": len(set(ids) - set(membership.ticker))}
    errors.extend(f"{name}={value}" for name, value in structural.items() if value)
    if not rows or rows != pq.ParquetFile(root / "daily_bars.parquet").metadata.num_rows:
        errors.append("Daily-bar row count is empty or inconsistent")
    if summary.get("n_daily_rows", rows) != rows or summary.get("n_dates", len(dates)) != len(dates):
        errors.append("Pipeline summary row/session counts disagree")
    if (date_counts == 0).any():
        errors.append(f"Sessions without any source bars={int((date_counts == 0).sum())}")
    if not usable_rows:
        errors.append("No rows have jointly positive finite adjusted close, volume and market cap")
    for field in ("adj_close", "volume", "market_cap"):
        if stats[field]["invalid_for_positive_value_filter"] == rows:
            errors.append(f"No positive finite {field} values")
    for key in ("duplicate_security_report_periods", "ttm_duplicate_security_report_periods", "financial_rows_with_unknown_ids",
                "ttm_rows_with_unknown_ids", "ttm_rows_with_invalid_dates",
                "missing_report_or_available_dates", "availability_before_report_end_rows", "availability_after_requested_end_rows"):
        if financials[key]:
            errors.append(f"{key}={financials[key]}")
    if (summary.get("n_financial_rows_model", financials["ttm_rows"]) != financials["ttm_rows"] or
        (financials["report_mapping_source"] == "financials_flat.parquet" and
         summary.get("n_financial_rows_flat", financials["report_rows"]) != financials["report_rows"])):
        errors.append("Pipeline summary financial row counts disagree")
    expected_invalid = financials["strict_ttm_audit"].get("invalid_windows")
    if expected_invalid is not None and financials["strict_ttm_invalid_rows_recounted"] != expected_invalid:
        errors.append("Strict TTM invalid-window recount differs from summary")
    calendar = calendar_audit(root)
    if calendar["status"] != "verified":
        errors.append("Exchange calendar check: " + calendar["status"])
    return {
        "status": "AUDIT_COMPLETE" if not errors else "SOURCE_CHECKS_FAILED", "errors": errors,
        "source": "compustat_wrds", "input_directory": str(root.resolve()),
        "required_artifact_count": len(REQUIRED), "all_six_required_artifacts_present": True,
        "observed_dates": {"count": len(dates), "first": str(dates.min().date()), "last": str(dates.max().date()),
                           "sessions_without_any_bars": int((date_counts == 0).sum())},
        "calendar_audit": calendar,
        "identifiers": {"metadata_securities": len(ids), "metadata_companies": int(metadata.gvkey.nunique()),
                        "membership_intervals": len(membership), "securities_with_bars": int(observed_ids.sum()),
                        "metadata_securities_without_bars": int((~observed_ids).sum()), **structural},
        "daily_bars": {"rows": rows, "fields": stats, "jointly_positive_price_volume_market_cap_rows": usable_rows,
                       "price_processing": summary.get("price_processing", {}),
                       "quality_denominator": "Downloaded source rows before universe/tradability filtering."},
        "yearly_rows": yearly.to_dict("records"),
        "extension_year_rows": {str(year): int(per_date.loc[per_date.date.dt.year.eq(year), "rows"].sum()) for year in (2025, 2026)},
        "recent_20_sessions": [{"date": str(row.date.date()), "rows": int(row.rows)} for row in per_date.tail(20).itertuples(index=False)],
        "financials": financials,
    }, per_date, yearly


class NumericChanges:
    def __init__(self):
        self.rows = self.changed = self.nonfinite_status_changes = self.zero_to_nonzero = 0
        self.absolute_overflow = self.relative_overflow = self.ratio_overflow = 0
        self.max_absolute = self.max_relative = self.ratio_min = self.ratio_max = None

    def update(self, old, new):
        old, new = np.asarray(old, dtype=float), np.asarray(new, dtype=float)
        with np.errstate(over="ignore", invalid="ignore"):
            changed = ~np.isclose(old, new, rtol=RTOL, atol=ATOL, equal_nan=True)
        finite = np.isfinite(old) & np.isfinite(new)
        self.rows += len(old)
        self.changed += int(changed.sum())
        self.nonfinite_status_changes += int((np.isfinite(old) != np.isfinite(new)).sum())
        self.zero_to_nonzero += int((finite & (old == 0) & (new != 0)).sum())
        if finite.any():
            with np.errstate(over="ignore"):
                absolute = np.abs(new[finite] - old[finite])
            self.absolute_overflow += int((~np.isfinite(absolute)).sum())
            if np.isfinite(absolute).any():
                value = float(absolute[np.isfinite(absolute)].max())
                self.max_absolute = value if self.max_absolute is None else max(self.max_absolute, value)
        usable = finite & (old != 0)
        if usable.any():
            with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
                relative = np.abs(new[usable] - old[usable]) / np.abs(old[usable])
                ratios = new[usable] / old[usable]
            self.relative_overflow += int((~np.isfinite(relative)).sum())
            self.ratio_overflow += int((~np.isfinite(ratios)).sum())
            if np.isfinite(relative).any():
                value = float(relative[np.isfinite(relative)].max())
                self.max_relative = value if self.max_relative is None else max(self.max_relative, value)
            if np.isfinite(ratios).any():
                low, high = float(ratios[np.isfinite(ratios)].min()), float(ratios[np.isfinite(ratios)].max())
                self.ratio_min = low if self.ratio_min is None else min(self.ratio_min, low)
                self.ratio_max = high if self.ratio_max is None else max(self.ratio_max, high)
        return changed

    def result(self):
        return {"matched_rows": self.rows, "changed_rows": self.changed,
                "nonfinite_status_changes": self.nonfinite_status_changes, "zero_to_nonzero_rows": self.zero_to_nonzero,
                "absolute_change_overflow_rows": self.absolute_overflow,
                "relative_change_overflow_rows": self.relative_overflow, "ratio_overflow_rows": self.ratio_overflow,
                "max_absolute_change_finite_pairs": self.max_absolute,
                "max_relative_change_nonzero_baseline": self.max_relative,
                "new_over_baseline_ratio_min": self.ratio_min, "new_over_baseline_ratio_max": self.ratio_max}


def _price_chunks(path, ids, first, last, batch_size):
    previous = None
    for frame in _frames(path, ["date", "ticker"] + list(PRICE_FIELDS), batch_size):
        dates = pd.DatetimeIndex(pd.to_datetime(frame.date))
        ni = ids.get_indexer(frame.ticker)
        if (ni < 0).any() or dates.hasnans:
            raise ValueError("Snapshot contains a date/security absent from its metadata")
        days = dates.to_numpy(dtype="datetime64[D]").astype(np.int64)
        keys = days * len(ids) + ni
        if (np.diff(keys) <= 0).any() or (previous is not None and len(keys) and keys[0] <= previous):
            raise ValueError("Snapshot price keys must be unique and sorted by date/security across all batches")
        if len(keys):
            previous = keys[-1]
        keep = (dates >= first) & (dates <= last)
        if keep.any():
            yield keys[keep], np.column_stack([_number(frame[field])[keep] for field in PRICE_FIELDS])


def compare_prices(old_root, new_root, old_metadata, new_metadata, old_dates, new_dates, batch_size=16384):
    ids = pd.Index(sorted(set(old_metadata.ticker) | set(new_metadata.ticker)))
    first, last = max(old_dates.min(), new_dates.min()), min(old_dates.max(), new_dates.max())
    if first > last:
        raise ValueError("Price snapshots have no overlapping dates")
    old_ids = set(old_metadata.ticker)
    new_id_flags = np.array([ticker not in old_ids for ticker in ids])
    left = iter(_price_chunks(old_root / "daily_bars.parquet", ids, first, last, batch_size))
    right = iter(_price_chunks(new_root / "daily_bars.parquet", ids, first, last, batch_size))
    a, b = next(left, None), next(right, None)
    ia = ib = matched = old_only = new_only = new_id_rows = any_changed = 0
    changes = {field: NumericChanges() for field in PRICE_FIELDS}
    while a is not None or b is not None:
        if a is None:
            keys = b[0][ib:]
            new_only += len(keys)
            new_id_rows += int(new_id_flags[keys % len(ids)].sum())
            b, ib = next(right, None), 0
            continue
        if b is None:
            old_only += len(a[0]) - ia
            a, ia = next(left, None), 0
            continue
        boundary = min(a[0][-1], b[0][-1])
        ea, eb = np.searchsorted(a[0], boundary, side="right"), np.searchsorted(b[0], boundary, side="right")
        ka, kb = a[0][ia:ea], b[0][ib:eb]
        _, ai, bi = np.intersect1d(ka, kb, assume_unique=True, return_indices=True)
        matched += len(ai)
        old_only += len(ka) - len(ai)
        new_only += len(kb) - len(bi)
        # All genuinely new security IDs are unmatched by construction.
        new_id_rows += int(new_id_flags[kb % len(ids)].sum())
        row_changed = np.zeros(len(ai), dtype=bool)
        for j, field in enumerate(PRICE_FIELDS):
            row_changed |= changes[field].update(a[1][ia + ai, j], b[1][ib + bi, j])
        any_changed += int(row_changed.sum())
        ia, ib = int(ea), int(eb)
        if ia == len(a[0]):
            a, ia = next(left, None), 0
        if ib == len(b[0]):
            b, ib = next(right, None), 0
    return {"overlap_first": str(first.date()), "overlap_last": str(last.date()),
            "matched_date_security_rows": matched, "matched_rows_with_any_field_change": any_changed,
            "baseline_only_rows_in_overlap": old_only, "new_only_rows_in_overlap": new_only,
            "new_only_rows_for_new_security_ids": new_id_rows,
            "new_only_rows_for_existing_security_ids": new_only - new_id_rows,
            "fields": {field: value.result() for field, value in changes.items()},
            "numeric_comparison": {"rtol": RTOL, "atol": ATOL, "equal_nan": True,
                                   "relative_change": "abs(new-baseline)/abs(baseline), finite pairs with nonzero baseline only"}}


def compare_metadata(old, new):
    old, new = old.set_index("ticker"), new.set_index("ticker")
    common = old.index.intersection(new.index)
    fields = ("delisted_utc", "dldtei", "dlrsni", "symbol")
    changes, examples = {}, []
    for field in fields:
        left = old.reindex(common).get(field, pd.Series(index=common, dtype=object)).astype("string").fillna("<missing>")
        right = new.reindex(common).get(field, pd.Series(index=common, dtype=object)).astype("string").fillna("<missing>")
        changed = left.ne(right)
        changes[field] = int(changed.sum())
        for ticker in common[changed][:10]:
            examples.append({"security": ticker, "field": field, "baseline": left.loc[ticker], "new": right.loc[ticker]})
    return {"common_security_ids": len(common), "new_security_ids": sorted(set(new.index) - set(old.index)),
            "removed_security_ids": sorted(set(old.index) - set(new.index)), "changed_fields": changes,
            "examples_first_ten_per_field": examples,
            "interpretation": "Current display/termination metadata revisions; no historical active-only universe reconstruction."}


def _scalar(value):
    if pd.isna(value):
        return None
    if isinstance(value, (pd.Timestamp, np.datetime64)):
        return pd.Timestamp(value).isoformat()
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else str(float(value))
    return str(value)


def compare_financials(old_root, new_root, old_metadata, batch_size=16384):
    name = "financials_flat.parquet" if all((root / "financials_flat.parquet").exists() for root in (old_root, new_root)) else "financials_ttm.parquet"
    old_schema, new_schema = (set(pq.ParquetFile(root / name).schema.names) for root in (old_root, new_root))
    candidates = list(FINANCIAL_NUMERIC + FINANCIAL_TEXT)
    fields = [field for field in candidates if field in old_schema and field in new_schema]
    numeric = {field: NumericChanges() for field in fields if field in FINANCIAL_NUMERIC}
    text_changes = {field: 0 for field in fields if field in FINANCIAL_TEXT}
    old_ids = set(old_metadata.ticker)
    matched = any_changed = 0
    with tempfile.TemporaryDirectory(prefix="sigma-source-audit-") as directory:
        with sqlite3.connect(str(Path(directory) / "reports.sqlite")) as db:
            db.execute("PRAGMA cache_size=-32768")
            db.execute("PRAGMA temp_store=FILE")
            db.execute("CREATE TABLE baseline (security TEXT, period TEXT, vals TEXT, matched INTEGER DEFAULT 0, PRIMARY KEY(security, period)) WITHOUT ROWID")
            db.execute("CREATE TABLE incoming (pos INTEGER, security TEXT, period TEXT, PRIMARY KEY(security, period)) WITHOUT ROWID")
            db.execute("CREATE TABLE new_keys (security TEXT, period TEXT, matched INTEGER, new_id INTEGER, PRIMARY KEY(security, period)) WITHOUT ROWID")
            for frame in _frames(old_root / name, ["ticker", "end_date"] + fields, batch_size):
                records = []
                for row in frame.itertuples(index=False, name=None):
                    records.append((str(row[0]), pd.Timestamp(row[1]).date().isoformat(), json.dumps([_scalar(value) for value in row[2:]])))
                try:
                    db.executemany("INSERT INTO baseline(security,period,vals) VALUES (?,?,?)", records)
                except sqlite3.IntegrityError as exc:
                    raise ValueError("Duplicate baseline financial security/report keys") from exc
            db.commit()
            for frame in _frames(new_root / name, ["ticker", "end_date"] + fields, batch_size):
                keys = [(str(ticker), pd.Timestamp(period).date().isoformat()) for ticker, period in zip(frame.ticker, frame.end_date)]
                db.execute("DELETE FROM incoming")
                try:
                    db.executemany("INSERT INTO incoming(pos,security,period) VALUES (?,?,?)", [(i, *key) for i, key in enumerate(keys)])
                    db.executemany("INSERT INTO new_keys VALUES (?,?,0,?)", [(*key, int(key[0] not in old_ids)) for key in keys])
                except sqlite3.IntegrityError as exc:
                    raise ValueError("Duplicate new financial security/report keys") from exc
                hits = db.execute("SELECT n.pos, b.vals FROM incoming n CROSS JOIN baseline b WHERE n.security=b.security AND n.period=b.period").fetchall()
                positions = [row[0] for row in hits]
                if hits:
                    before = pd.DataFrame([json.loads(row[1]) for row in hits], columns=fields)
                    after = frame.iloc[positions]
                    changed = np.zeros(len(hits), dtype=bool)
                    for field in fields:
                        if field in numeric:
                            changed |= numeric[field].update(_number(before[field]), _number(after[field]))
                        else:
                            left = before[field].map(_scalar).to_numpy()
                            right = after[field].map(_scalar).to_numpy()
                            different = left != right
                            text_changes[field] += int(different.sum())
                            changed |= different
                    matched += len(hits)
                    any_changed += int(changed.sum())
                    matched_keys = [keys[position] for position in positions]
                    db.executemany("UPDATE baseline SET matched=1 WHERE security=? AND period=?", matched_keys)
                    db.executemany("UPDATE new_keys SET matched=1 WHERE security=? AND period=?", matched_keys)
                db.commit()
            old_first, old_last, old_count = db.execute("SELECT MIN(period),MAX(period),COUNT(*) FROM baseline").fetchone()
            new_first, new_last, new_count = db.execute("SELECT MIN(period),MAX(period),COUNT(*) FROM new_keys").fetchone()
            first = max(old_first, new_first) if old_count and new_count else None
            last = min(old_last, new_last) if old_count and new_count else None
            if first is not None and first <= last:
                old_only = db.execute("SELECT COUNT(*) FROM baseline WHERE matched=0 AND period BETWEEN ? AND ?", (first, last)).fetchone()[0]
                new_only, new_ids = db.execute("SELECT COUNT(*),COALESCE(SUM(new_id),0) FROM new_keys WHERE matched=0 AND period BETWEEN ? AND ?", (first, last)).fetchone()
            else:
                old_only = new_only = new_ids = 0
    return {"artifact": name, "key": ["ticker", "end_date"], "baseline_rows": old_count, "new_rows": new_count,
            "matched_report_keys": matched, "matched_reports_with_any_revision": any_changed,
            "overlap_report_first": first, "overlap_report_last": last,
            "baseline_only_report_keys_in_overlap": old_only, "new_only_report_keys_in_overlap": new_only,
            "new_only_report_keys_for_new_security_ids": new_ids,
            "new_only_report_keys_for_existing_security_ids": new_only - new_ids,
            "numeric_fields": {field: counter.result() for field, counter in numeric.items()},
            "changed_metadata_fields": text_changes,
            "fields_only_in_new": sorted((new_schema - old_schema) & set(candidates)),
            "fields_only_in_baseline": sorted((old_schema - new_schema) & set(candidates)),
            "interpretation": "Snapshot revisions in standardized reports; availability-date revisions are compared as values, not as matching keys."}


def _artifact_names(root):
    return list(REQUIRED) + [name for name in ("financials_flat.parquet", "financials_ambiguous_periods.csv") if (root / name).exists()]


def _fingerprint(root):
    return {name: (stat.st_size, stat.st_mtime_ns, stat.st_ino)
            for name in _artifact_names(root) if (stat := (root / name).stat())}


def _hashes(root):
    result = {}
    for name in _artifact_names(root):
        path = root / name
        before = path.stat()
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024**2), b""):
                digest.update(chunk)
        after = path.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise ValueError(f"Input changed during hashing: {name}")
        result[name] = {"bytes": after.st_size, "sha256": digest.hexdigest()}
    return result


def run(input_dir, output_dir, baseline_dir=None, *, batch_size=16384):
    root, out = Path(input_dir).resolve(), Path(output_dir).resolve()
    baseline = Path(baseline_dir).resolve() if baseline_dir else None
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if out.is_relative_to(root) or (baseline and out.is_relative_to(baseline)):
        raise ValueError("Use a separate audit output directory outside the source inputs")
    # System allocation avoids Arrow retaining large freed pools between scans.
    pa.set_memory_pool(pa.system_memory_pool())
    initial = _fingerprint(root)
    initial_baseline = _fingerprint(baseline) if baseline else None
    print("Auditing projected WRDS source rows", flush=True)
    quality, per_date, yearly = audit_sources(root, batch_size)
    quality["input_artifacts"] = _hashes(root)
    comparison = None
    if baseline and not quality["errors"]:
        print("Comparing historical source snapshots", flush=True)
        _, new_metadata, new_dates = _header(root)
        _, old_metadata, old_dates = _header(baseline)
        comparison = {
            "baseline_directory": str(baseline), "new_directory": str(root),
            "prices": compare_prices(baseline, root, old_metadata, new_metadata, old_dates, new_dates, batch_size),
            "metadata": compare_metadata(old_metadata, new_metadata),
            "financials": compare_financials(baseline, root, old_metadata, batch_size),
            "baseline_artifact_hashes": _hashes(baseline),
            "limitations": ["Snapshot differences do not by themselves identify errors or economic events.",
                            "Standardized Compustat financials are not an as-reported vintage database.",
                            "New-security rows are separated from revisions of existing date/security keys."],
        }
    quality["audit_peak_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    quality["audit_method"] = {"batch_size": batch_size, "price_comparison": "Sorted merge of projected batches",
                               "financial_comparison": "Temporary on-disk SQLite report-key index; 32 MB page cache",
                               "hashing": "SHA256 in 1 MB chunks"}
    if quality["audit_peak_rss_mb"] >= 1024:
        quality["errors"].append("Audit process peak RSS reached 1 GB")
        quality["status"] = "SOURCE_CHECKS_FAILED"
    if initial != _fingerprint(root) or (baseline and initial_baseline != _fingerprint(baseline)):
        raise ValueError("An input artifact changed during the audit; rerun after source collection completes")
    out.mkdir(parents=True, exist_ok=True)
    (out / "source_quality.json").write_text(json.dumps(quality, indent=2, allow_nan=False))
    yearly.to_csv(out / "source_rows_by_year.csv", index=False)
    per_date.tail(20).to_csv(out / "recent_20_session_counts.csv", index=False)
    if comparison is not None:
        (out / "snapshot_comparison.json").write_text(json.dumps(comparison, indent=2, allow_nan=False))
    print(json.dumps({"status": quality["status"], "rows": quality["daily_bars"]["rows"],
                      "peak_rss_mb": quality["audit_peak_rss_mb"], "output": str(out)}), flush=True)
    return quality


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--baseline-dir")
    args = parser.parse_args()
    result = run(**vars(args))
    if result["errors"]:
        raise SystemExit(2)
