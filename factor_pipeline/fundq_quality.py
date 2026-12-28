"""Conservative handling of nonunique company/period FUNDQ observations.

WRDS's QUARTERIZE macro identifies fiscal-calendar FYR as part of the key:
https://wrds-www.wharton.upenn.edu/pages/wrds-research/macros/wrds-macro-quarterize/
Different fiscal calendars can therefore coexist for the same GVKEY/DATADATE.
Without a justified choice of fiscal basis, this module quarantines the whole
ambiguous period and retains all original observations for audit.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


_KEYS = ["gvkey", "datadate"]
_DERIVED = {"available_date", "availability_source", "fundq_ambiguous"}
_AUDIT_FIELDS = ["source_row_position", "duplicate_status", "conflicting_columns",
                 "candidate_available_date", "quarantine_available_date"]


def quarantine_fundq_duplicates(raw: pd.DataFrame, lag_days: int = 60) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return one row per company/period plus the complete duplicate evidence.

    Identical observations collapse safely. Conflicting observations become a
    single ``fundq_ambiguous=True`` row with missing statements and fiscal labels.
    Its availability is the earliest candidate availability, so no candidate's
    figures or earlier financial snapshot can masquerade as the disputed report.

    Inputs contain normalized FUNDQ fields, including GVKEY, DATADATE, RDQ,
    FYEARQ and FQTR. Existing availability dates/sources are preserved; otherwise
    RDQ+1 or DATADATE+lag_days reproduces the provider's availability convention.
    All input fields other than company/date and availability metadata are
    cleared on a marker, including FYR when present. No value is replaced by 0.

    Callers must retain markers through TTM construction, block YTD differencing
    across them, and prevent daily forward filling over their missing values.
    Summary counts live in clean.attrs['fundq_duplicate_summary'] and
    audit.attrs['summary']; audit rows contain the original duplicate values.
    """
    if isinstance(lag_days, bool) or not isinstance(lag_days, int) or lag_days < 1:
        raise ValueError("lag_days must be a positive integer")
    required = {"gvkey", "datadate", "rdq", "fyearq", "fqtr"}
    if not raw.empty and required - set(raw.columns):
        raise ValueError(f"FUNDQ rows are missing columns: {', '.join(sorted(required - set(raw.columns)))}")
    data = raw.copy().reset_index(drop=True)
    if data.empty:
        for column in required - set(data.columns):
            data[column] = pd.Series(dtype="object")
    data["datadate"] = pd.to_datetime(data["datadate"], errors="coerce").dt.normalize()
    data["rdq"] = pd.to_datetime(data["rdq"], errors="coerce").dt.normalize()
    if data["gvkey"].isna().any() or data["datadate"].isna().any():
        raise ValueError("FUNDQ rows require a nonmissing GVKEY and valid DATADATE.")
    valid_rdq = data["rdq"].notna() & data["rdq"].ge(data["datadate"])
    if "available_date" in data:
        data["available_date"] = pd.to_datetime(data["available_date"], errors="coerce").dt.normalize()
        if data["available_date"].isna().any():
            raise ValueError("FUNDQ available_date must be valid when provided.")
    else:
        data["available_date"] = (data["rdq"] + pd.Timedelta(days=1)).where(
            valid_rdq, data["datadate"] + pd.Timedelta(days=lag_days))
    if "availability_source" not in data:
        data["availability_source"] = np.where(valid_rdq, "compustat_rdq_plus_one_day", "end_date_plus_lag")
    data["fundq_ambiguous"] = False
    duplicate_mask = data.duplicated(_KEYS, keep=False)
    keep = ~duplicate_mask
    evidence = []
    identical_groups = identical_removed = ambiguous_groups = ambiguous_rows = 0
    ambiguous_companies: set[str] = set()
    compare_columns = [column for column in data if column != "fundq_ambiguous"]
    for _, group in data.loc[duplicate_mask].groupby(_KEYS, sort=False, dropna=False):
        same = len(group[compare_columns].drop_duplicates()) == 1
        conflicting = [column for column in compare_columns if group[column].nunique(dropna=False) > 1]
        audit_group = group.copy()
        audit_group["source_row_position"] = group.index
        audit_group["candidate_available_date"] = group["available_date"]
        audit_group["conflicting_columns"] = ",".join(conflicting)
        audit_group["quarantine_available_date"] = pd.NaT
        if same:
            # Every retained field is identical, so row order cannot affect the
            # retained observation. Both/all original copies remain in audit.
            keep.loc[group.index[0]] = True
            identical_groups += 1
            identical_removed += len(group) - 1
            audit_group["duplicate_status"] = "identical_duplicate_collapsed"
        else:
            earliest = group["available_date"].min()
            position = group.index[0]
            # Reuse a storage slot, clearing every disputed field. Updating the
            # existing columns also preserves nullable WRDS dtypes without an
            # all-NA concat changing their dtype or producing a FutureWarning.
            value_columns = [column for column in data if column not in set(_KEYS) | _DERIVED | {"rdq"}]
            data.loc[position, value_columns] = np.nan
            data.loc[position, "rdq"] = pd.NaT
            data.loc[position, "available_date"] = earliest
            data.loc[position, "availability_source"] = "ambiguous_fundq_quarter"
            data.loc[position, "fundq_ambiguous"] = True
            keep.loc[position] = True
            ambiguous_groups += 1
            ambiguous_rows += len(group)
            ambiguous_companies.add(str(group["gvkey"].iloc[0]))
            audit_group["duplicate_status"] = "ambiguous_quarter_quarantined"
            audit_group["quarantine_available_date"] = earliest
        evidence.append(audit_group)
    clean = data.loc[keep].sort_values(_KEYS).reset_index(drop=True)
    clean["fundq_ambiguous"] = clean["fundq_ambiguous"].astype(bool)
    audit = pd.concat(evidence, ignore_index=True) if evidence else pd.DataFrame(columns=list(data.columns) + _AUDIT_FIELDS)
    if not audit.empty:
        audit = audit.sort_values(_KEYS + ["source_row_position"]).reset_index(drop=True)
    summary = {
        "policy": "identical_rows_collapsed_conflicting_periods_quarantined",
        "input_rows": len(data),
        "output_company_periods": len(clean),
        "identical_duplicate_groups": identical_groups,
        "identical_duplicate_rows_removed": identical_removed,
        "ambiguous_company_periods": ambiguous_groups,
        "ambiguous_source_rows": ambiguous_rows,
        "ambiguous_companies": len(ambiguous_companies),
    }
    clean.attrs["fundq_duplicate_summary"] = summary.copy()
    audit.attrs["summary"] = summary.copy()
    return clean, audit
