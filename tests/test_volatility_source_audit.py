import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts.audit_volatility_sources import (
    REQUIRED, NumericChanges, _header, audit_sources, compare_financials,
    compare_prices, run,
)


def _snapshot(root, *, newer=False):
    root.mkdir()
    ids = ["001111_01", "003333_01" if newer else "002222_01"]
    dates = pd.to_datetime(["2025-12-31", "2026-01-02", "2026-01-05"][:3 if newer else 2])
    metadata = pd.DataFrame({
        "ticker": ids, "gvkey": [ticker.split("_")[0] for ticker in ids], "iid": "01",
        "symbol": ["A", "C" if newer else "B"], "source": "compustat_wrds",
        "dldtei": ["2026-01-04" if newer else None, None],
        "delisted_utc": ["2026-01-04" if newer else None, None],
        "dlrsni": ["02" if newer else None, None],
    })
    metadata.to_csv(root / "tickers.csv", index=False)
    pd.DataFrame({"date": dates}).to_csv(root / "dates.csv", index=False)
    metadata[["ticker", "gvkey", "iid", "source"]].to_parquet(root / "nasdaq_membership.parquet", index=False)
    records = []
    for i, date in enumerate(dates):
        for ticker in ids:
            records.append({
                "date": date, "ticker": ticker, "gvkey": ticker.split("_")[0], "iid": "01",
                "source": "compustat_wrds", "adj_close": 10.0 + i, "raw_close": 20.0 + 2 * i,
                "volume": 100.0, "raw_volume": 100.0, "market_cap": 1000.0,
            })
    bars = pd.DataFrame(records).sort_values(["date", "ticker"]).reset_index(drop=True)
    if newer:
        bars.loc[0, ["adj_close", "volume"]] = [5.0, 200.0]
        bars.loc[2, ["raw_close", "market_cap"]] = [np.nan, 2000.0]
    else:
        bars.loc[2, "market_cap"] = 0.0
    bars.to_parquet(root / "daily_bars.parquet", index=False)
    reports = pd.DataFrame({
        "ticker": ids, "end_date": pd.Timestamp("2025-09-30"),
        "available_date": pd.to_datetime(["2025-11-02" if newer else "2025-11-01", "2025-11-01"]),
        "availability_source": "rdq_plus_1", "fiscal_year": 2025.0, "fiscal_period": "Q3",
        "revenues": [110.0 if newer else 100.0, 100.0], "assets": 500.0, "net_income": 10.0,
    })
    if newer:
        extra = reports.iloc[[0]].copy()
        extra["end_date"] = pd.Timestamp("2025-12-31")
        extra["available_date"] = pd.Timestamp("2026-01-03")
        extra["fiscal_period"] = "Q4"
        reports = pd.concat([reports, extra], ignore_index=True)
    reports.to_parquet(root / "financials_flat.parquet", index=False)
    reports.assign(ttm_window_valid=True, ttm_continuity_basis="fiscal_quarters").to_parquet(root / "financials_ttm.parquet", index=False)
    summary = {
        "data_policy": {"source": "compustat_wrds"},
        "params": {"start": str(dates.min().date()), "end": str(dates.max().date())},
        "n_daily_rows": len(bars), "n_dates": len(dates), "n_tickers": len(ids),
        "n_financial_rows_flat": len(reports), "n_financial_rows_model": len(reports),
        "financial_processing": {"ttm_continuity_audit": {"invalid_windows": 0, "valid_windows": len(reports)}},
    }
    (root / "pipeline_summary.json").write_text(json.dumps(summary))
    return root


@pytest.fixture
def snapshots(tmp_path):
    return _snapshot(tmp_path / "baseline"), _snapshot(tmp_path / "new", newer=True)


def _digests(root):
    return {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in root.iterdir()}


def test_complete_audit_finds_source_revisions_and_preserves_inputs(snapshots, tmp_path):
    old, new = snapshots
    before = (_digests(old), _digests(new))
    out = tmp_path / "audit"
    quality = run(new, out, old, batch_size=1)
    assert quality["status"] == "AUDIT_COMPLETE"
    assert quality["calendar_audit"]["status"] == "verified"
    assert quality["calendar_audit"]["expected_sessions"] == 3
    assert quality["extension_year_rows"] == {"2025": 2, "2026": 4}
    assert quality["daily_bars"]["fields"]["raw_close"]["missing_or_nonfinite"] == 1
    assert quality["financials"]["availability_provenance"] == {"rdq_plus_1": 3}
    assert quality["financials"]["strict_ttm_invalid_rows_recounted"] == 0
    assert set(REQUIRED) <= set(quality["input_artifacts"])
    assert all(len(item["sha256"]) == 64 for item in quality["input_artifacts"].values())
    comparison = json.loads((out / "snapshot_comparison.json").read_text())
    prices = comparison["prices"]
    assert prices["matched_date_security_rows"] == 2
    assert prices["matched_rows_with_any_field_change"] == 2
    assert prices["baseline_only_rows_in_overlap"] == 2
    assert prices["new_only_rows_for_new_security_ids"] == 2
    assert prices["new_only_rows_for_existing_security_ids"] == 0
    assert prices["fields"]["adj_close"]["new_over_baseline_ratio_min"] == 0.5
    assert prices["fields"]["volume"]["max_relative_change_nonzero_baseline"] == 1.0
    assert prices["fields"]["raw_close"]["nonfinite_status_changes"] == 1
    assert prices["fields"]["market_cap"]["zero_to_nonzero_rows"] == 1
    metadata = comparison["metadata"]
    assert metadata["new_security_ids"] == ["003333_01"]
    assert metadata["removed_security_ids"] == ["002222_01"]
    assert metadata["changed_fields"]["delisted_utc"] == 1
    financials = comparison["financials"]
    assert financials["matched_report_keys"] == financials["matched_reports_with_any_revision"] == 1
    assert financials["changed_metadata_fields"]["available_date"] == 1
    assert financials["numeric_fields"]["revenues"]["changed_rows"] == 1
    assert financials["new_only_report_keys_for_new_security_ids"] == 1
    assert financials["baseline_only_report_keys_in_overlap"] == 1
    assert len(pd.read_csv(out / "recent_20_session_counts.csv")) == 3
    assert before == (_digests(old), _digests(new))


@pytest.mark.parametrize("batch_size", [1, 2, 3, 7])
def test_price_merge_does_not_depend_on_batch_boundaries(snapshots, batch_size):
    old, new = snapshots
    _, old_metadata, old_dates = _header(old)
    _, new_metadata, new_dates = _header(new)
    result = compare_prices(old, new, old_metadata, new_metadata, old_dates, new_dates, batch_size)
    assert result["matched_date_security_rows"] == result["new_only_rows_in_overlap"] == 2
    assert result["baseline_only_rows_in_overlap"] == 2
    assert result["fields"]["adj_close"]["changed_rows"] == 1
    assert result["fields"]["adj_close"]["max_relative_change_nonzero_baseline"] == 0.5


def test_price_merge_rejects_duplicate_keys_across_batches(snapshots):
    old, new = snapshots
    bars = pd.read_parquet(new / "daily_bars.parquet")
    pd.concat([bars.iloc[[0]], bars], ignore_index=True).to_parquet(new / "daily_bars.parquet", index=False)
    _, old_metadata, old_dates = _header(old)
    _, new_metadata, new_dates = _header(new)
    with pytest.raises(ValueError, match="unique and sorted"):
        compare_prices(old, new, old_metadata, new_metadata, old_dates, new_dates, batch_size=1)


def test_financial_revisions_reject_duplicate_report_keys(snapshots):
    old, new = snapshots
    reports = pd.read_parquet(new / "financials_flat.parquet")
    pd.concat([reports, reports.iloc[[0]]], ignore_index=True).to_parquet(new / "financials_flat.parquet", index=False)
    with pytest.raises(ValueError, match="Duplicate new financial"):
        compare_financials(old, new, _header(old)[1], batch_size=1)


def test_valid_calendar_axis_cannot_hide_a_session_without_bars(snapshots):
    _, new = snapshots
    bars = pd.read_parquet(new / "daily_bars.parquet")
    bars = bars.loc[bars.date.ne(pd.Timestamp("2026-01-02"))]
    bars.to_parquet(new / "daily_bars.parquet", index=False)
    quality, _, _ = audit_sources(new, batch_size=1)
    assert quality["calendar_audit"]["status"] == "verified"
    assert quality["status"] == "SOURCE_CHECKS_FAILED"
    assert any("Sessions without any source bars=1" == error for error in quality["errors"])


def test_exchange_calendar_detects_a_missing_session_in_axis(snapshots):
    _, new = snapshots
    dates = pd.read_csv(new / "dates.csv")
    dates.loc[dates.date.ne("2026-01-02")].to_csv(new / "dates.csv", index=False)
    quality, _, _ = audit_sources(new, batch_size=2)
    assert quality["calendar_audit"]["status"] == "calendar_mismatch"
    assert quality["calendar_audit"]["missing_sessions"] == ["2026-01-02"]
    assert "2026-01-01" not in quality["calendar_audit"]["missing_sessions"]


def test_ttm_ids_and_summary_counts_are_audited_independently(snapshots):
    _, new = snapshots
    ttm = pd.read_parquet(new / "financials_ttm.parquet")
    ttm.loc[0, "ticker"] = "999999_01"
    ttm.iloc[:2].to_parquet(new / "financials_ttm.parquet", index=False)
    quality, _, _ = audit_sources(new, batch_size=1)
    assert "ttm_rows_with_unknown_ids=1" in quality["errors"]
    assert "Pipeline summary financial row counts disagree" in quality["errors"]


def test_no_output_inside_source_and_all_six_artifacts_required(snapshots, tmp_path):
    old, new = snapshots
    with pytest.raises(ValueError, match="outside the source"):
        run(new, old / "audit", old)
    (new / "financials_ttm.parquet").unlink()
    with pytest.raises(ValueError, match="Incomplete WRDS"):
        audit_sources(new)


def test_numeric_summary_handles_nonfinite_values_and_overflow_as_strict_json():
    changes = NumericChanges()
    changes.update([np.nan, 0, 1, -1e308, 1e-308], [2, 5, np.nan, 1e308, 1e308])
    result = changes.result()
    assert result["changed_rows"] == 5
    assert result["nonfinite_status_changes"] == 2
    assert result["zero_to_nonzero_rows"] == 1
    assert result["absolute_change_overflow_rows"] == 1
    assert result["relative_change_overflow_rows"] == 2
    assert result["ratio_overflow_rows"] == 1
    json.dumps(result, allow_nan=False)
