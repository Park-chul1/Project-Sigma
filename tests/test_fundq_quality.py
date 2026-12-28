from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from factor_pipeline.fundq_quality import quarantine_fundq_duplicates


def statement(**changes):
    return {"gvkey": "001234", "datadate": "2024-03-31", "rdq": "2024-04-25",
            "fyearq": 2024, "fqtr": 1, "fyr": 12, "atq": 100., "revtq": 20.,
            "niq": 6., "oancfy": 8., "capxy": 2.} | changes


def test_unique_rows_retain_values_and_existing_availability():
    raw = pd.DataFrame([statement(available_date="2024-05-03", availability_source="established_policy")])
    clean, audit = quarantine_fundq_duplicates(raw)
    assert clean.loc[0, "available_date"] == pd.Timestamp("2024-05-03")
    assert clean.loc[0, "availability_source"] == "established_policy"
    assert clean.loc[0, "revtq"] == 20. and clean.loc[0, "oancfy"] == 8.
    assert not clean.loc[0, "fundq_ambiguous"] and audit.empty
    assert clean.attrs["fundq_duplicate_summary"]["ambiguous_company_periods"] == 0


def test_identical_rows_collapse_safely_and_preserve_all_original_evidence():
    row = statement(oancfy=np.nan)
    clean, audit = quarantine_fundq_duplicates(pd.DataFrame([row, row.copy(), row.copy()]))
    assert len(clean) == 1 and not clean.iloc[0]["fundq_ambiguous"]
    assert clean.iloc[0]["available_date"] == pd.Timestamp("2024-04-26")
    assert audit["duplicate_status"].eq("identical_duplicate_collapsed").all()
    assert audit["source_row_position"].tolist() == [0, 1, 2]
    assert audit["oancfy"].isna().all()
    assert audit.attrs["summary"]["identical_duplicate_rows_removed"] == 2


@pytest.mark.parametrize("change", [{"fqtr": 2}, {"fyr": 6}, {"fyearq": 2025}, {"revtq": 21.}, {"oancfy": np.nan}])
def test_conflicting_fiscal_labels_or_amounts_quarantine_whole_period(change):
    clean, audit = quarantine_fundq_duplicates(pd.DataFrame([statement(), statement(**change)]))
    assert len(clean) == 1 and clean.iloc[0]["fundq_ambiguous"]
    assert clean[["fyearq", "fqtr", "fyr", "atq", "revtq", "niq", "oancfy", "capxy"]].isna().all().all()
    assert pd.isna(clean.iloc[0]["rdq"])
    assert clean.iloc[0]["availability_source"] == "ambiguous_fundq_quarter"
    assert audit["duplicate_status"].eq("ambiguous_quarter_quarantined").all()
    assert next(iter(change)) in audit.iloc[0]["conflicting_columns"]
    assert audit.attrs["summary"]["ambiguous_source_rows"] == 2


def test_marker_uses_earliest_candidate_availability_without_choosing_financials():
    raw = pd.DataFrame([
        statement(rdq="2024-07-31", revtq=30.),
        statement(rdq=None, revtq=20.),
        statement(rdq="2024-04-25", revtq=10.),
    ])
    clean, audit = quarantine_fundq_duplicates(raw)
    assert clean.iloc[0]["available_date"] == pd.Timestamp("2024-04-26")
    assert audit["candidate_available_date"].tolist() == list(pd.to_datetime(["2024-08-01", "2024-05-30", "2024-04-26"]))
    assert audit["quarantine_available_date"].eq(pd.Timestamp("2024-04-26")).all()
    assert audit["revtq"].tolist() == [30., 20., 10.]


def test_invalid_report_date_uses_existing_lag_convention():
    clean, _ = quarantine_fundq_duplicates(pd.DataFrame([statement(rdq="2024-03-01")]), lag_days=70)
    assert clean.iloc[0]["available_date"] == pd.Timestamp("2024-06-09")
    assert clean.iloc[0]["availability_source"] == "end_date_plus_lag"


def test_quarantine_is_order_independent_and_does_not_discard_other_periods_or_companies():
    raw = pd.DataFrame([
        statement(), statement(fqtr=2),
        statement(datadate="2024-06-30", rdq="2024-07-25", fqtr=2, oancfy=19.),
        statement(gvkey="005678", revtq=50.),
    ])
    clean, audit = quarantine_fundq_duplicates(raw)
    shuffled, _ = quarantine_fundq_duplicates(raw.iloc[::-1])
    pd.testing.assert_frame_equal(clean, shuffled)
    assert len(clean) == 3 and len(audit) == 2
    assert clean.loc[clean["datadate"].eq(pd.Timestamp("2024-06-30")), "oancfy"].iloc[0] == 19.
    assert clean.loc[clean["gvkey"].eq("005678"), "revtq"].iloc[0] == 50.


def test_nullable_wrds_columns_are_supported_and_missing_is_not_zero():
    raw = pd.DataFrame([statement(), statement(fqtr=2, oancfy=pd.NA)])
    numeric = [c for c in raw if c not in {"gvkey", "datadate", "rdq"}]
    raw[numeric] = raw[numeric].astype("Float64")
    clean, audit = quarantine_fundq_duplicates(raw)
    assert clean[numeric].isna().all().all()
    assert audit["oancfy"].isna().sum() == 1


def test_empty_input_retains_helper_contract():
    clean, audit = quarantine_fundq_duplicates(pd.DataFrame())
    assert clean.empty and audit.empty
    assert {"fundq_ambiguous", "available_date", "availability_source"}.issubset(clean)
    assert audit.attrs["summary"]["input_rows"] == 0


@pytest.mark.parametrize("lag", [0, -1, True, 1.5])
def test_invalid_lag_fails(lag):
    with pytest.raises(ValueError, match="positive integer"):
        quarantine_fundq_duplicates(pd.DataFrame([statement()]), lag_days=lag)
