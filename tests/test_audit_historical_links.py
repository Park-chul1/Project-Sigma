from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from tools.audit_historical_links import STATEMENT_COLUMNS, audit_historical_outputs, main


@pytest.fixture
def saved_outputs(tmp_path):
    """Hand-written evidence, independent of the production matching code."""
    root = tmp_path / "processed"
    folder = root / "fundamental_link_audit"
    folder.mkdir(parents=True)
    link = dict(ticker="10001", gvkey="001234", link_start_date="2020-01-01", link_end_date="2021-12-31")
    pd.DataFrame([link]).to_parquet(folder / "links.parquet", index=False)
    pd.DataFrame([dict(permno=10001, cusip="00123410", from_date=None, thru_date=None)]).to_parquet(folder / "crsp_history.parquet", index=False)
    pd.DataFrame([dict(gvkey="001234", iid="01", cusip="001234100", from_date="1900-01-01", thru_date="2900-01-01")]).to_parquet(folder / "compustat_history.parquet", index=False)
    candidate = link | dict(status="accepted", link_method="historical_cusip8_exact", permno=10001,
                            iid="01", cusip8="00123410", crsp_row_id=0, compustat_row_id=0,
                            crsp_cusip="00123410", compustat_cusip="001234100",
                            candidate_start_date="2020-01-01", candidate_end_date="2021-12-31")
    pd.DataFrame([candidate]).to_parquet(folder / "candidates.parquet", index=False)
    link_summary = dict(method="historical_cusip", start="2020-01-01", end="2021-12-31")
    (folder / "summary.json").write_text(json.dumps(link_summary))
    flat = pd.DataFrame([link | dict(available_date="2020-05-01", end_date="2020-03-31", fundq_ambiguous=False),
                         link | dict(available_date="2020-08-01", end_date="2020-06-30", fundq_ambiguous=True),
                         link | dict(available_date="2020-11-01", end_date="2020-09-30", fundq_ambiguous=False)])
    for col in STATEMENT_COLUMNS:
        flat[col] = [10., np.nan, 12.]
    flat.to_parquet(root / "financials_flat.parquet", index=False)
    ttm = flat.copy()
    ttm["ttm_fundq_ambiguous"] = [False, True, True]
    from tools.audit_historical_links import FLOW_COLUMNS
    ttm.loc[2, FLOW_COLUMNS] = np.nan
    ttm.to_parquet(root / "financials_ttm.parquet", index=False)
    summary = dict(data_policy=dict(source="crsp_wrds", fundamentals_link_method="historical_cusip", bottom_market_cap_fraction=.20),
                   kept_fundamental_factors=["book_to_market"], n_fundamental_factors_kept=1,
                   n_financial_rows_flat=3, n_financial_rows_model=3)
    (root / "pipeline_summary.json").write_text(json.dumps(summary))
    pd.DataFrame({"factor": ["book_to_market"]}).to_csv(root / "factor_names.csv", index=False)
    return root


def change_table(root, name, update):
    path = root / name
    frame = pd.read_parquet(path)
    update(frame)
    frame.to_parquet(path, index=False)


def test_passes_independent_source_evidence_and_preserves_input_files(saved_outputs):
    before = {path: path.read_bytes() for path in saved_outputs.rglob("*") if path.is_file()}
    result = audit_historical_outputs(saved_outputs)
    assert result["passed"], result
    assert result["counts"]["flat_quarantine_rows"] == 1
    assert result["counts"]["ttm_quarantine_window_rows"] == 2
    assert before == {path: path.read_bytes() for path in saved_outputs.rglob("*") if path.is_file()}


@pytest.mark.parametrize("table,column,value,check", [
    ("compustat_history", "cusip", "001234200", "source_cusip_identity"),
    ("compustat_history", "from_date", "2020-06-01", "candidate_segment_within_sources"),
    ("candidates", "crsp_row_id", 2, "candidate_source_evidence"),
    ("candidates", "gvkey", "005678", "source_security_identity"),
    ("links", "link_start_date", "2020-01-02", "links_equal_accepted_evidence"),
])
def test_rejects_corrupted_source_or_uncovered_link(saved_outputs, table, column, value, check):
    change_table(saved_outputs, f"fundamental_link_audit/{table}.parquet", lambda frame: frame.__setitem__(column, value))
    result = audit_historical_outputs(saved_outputs)
    assert not result["passed"] and result["checks"][check]["failures"] > 0


def test_rejects_overlapping_distinct_companies_and_ambiguous_dates(saved_outputs):
    folder = saved_outputs / "fundamental_link_audit"
    links = pd.read_parquet(folder / "links.parquet")
    other = links.assign(gvkey="005678", link_start_date="2020-07-01")
    pd.concat([links, other]).to_parquet(folder / "links.parquet", index=False)
    candidates = pd.read_parquet(folder / "candidates.parquet")
    overlap = candidates.assign(status="ambiguous_company", link_start_date="2020-07-01")
    pd.concat([candidates, overlap]).to_parquet(folder / "candidates.parquet", index=False)
    result = audit_historical_outputs(saved_outputs)
    assert not result["passed"]
    assert result["checks"]["no_distinct_company_overlap"]["failures"] == 1
    assert result["checks"]["accepted_excludes_ambiguous_dates"]["failures"] == 1


@pytest.mark.parametrize("filename,index,column,value,check", [
    ("financials_flat", 1, "assets", 100., "flat_quarantine"),
    ("financials_ttm", 2, "revenues", 40., "ttm_quarantine"),
    ("financials_ttm", 2, "ttm_fundq_ambiguous", False, "ttm_quarantine_window"),
])
def test_rejects_finite_quarantine_values_or_missing_ttm_barriers(saved_outputs, filename, index, column, value, check):
    change_table(saved_outputs, f"{filename}.parquet", lambda frame: frame.loc.__setitem__((index, column), value))
    result = audit_historical_outputs(saved_outputs)
    assert not result["passed"] and result["checks"][check]["failures"] == 1


def test_rejects_changed_market_cap_or_price_only_policy(saved_outputs):
    path = saved_outputs / "pipeline_summary.json"
    summary = json.loads(path.read_text())
    summary["data_policy"]["bottom_market_cap_fraction"] = .15
    summary["kept_fundamental_factors"] = []
    path.write_text(json.dumps(summary))
    result = audit_historical_outputs(saved_outputs)
    assert not result["passed"]
    assert result["checks"]["market_cap_policy"]["failures"] == 1
    assert result["checks"]["full_fundamental_model"]["failures"] == 1


def test_cli_optional_report_and_missing_outputs(saved_outputs, tmp_path):
    report = tmp_path / "audit.json"
    assert main([str(saved_outputs), "--write-json", str(report)]) == 0
    assert json.loads(report.read_text())["passed"]
    assert main([str(tmp_path / "does-not-exist")]) == 1
