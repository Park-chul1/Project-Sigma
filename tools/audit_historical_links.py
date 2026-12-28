"""Read-only checks of saved independent CRSP/Compustat link evidence.

This audit does not call the production matcher, rebuild daily matrices, or
connect to WRDS. It checks consistency with the saved source observations; it
cannot establish that a derived link is equivalent to licensed CCM.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import date, datetime, timezone
import json
from pathlib import Path
import re
from typing import Any

import numpy as np
import pandas as pd


FLOW_COLUMNS = ["revenues", "cost_of_revenue", "gross_profit", "operating_income",
                "net_income", "operating_cash_flow", "capex", "free_cash_flow"]
STATEMENT_COLUMNS = FLOW_COLUMNS + ["assets", "current_assets", "liabilities", "current_liabilities",
                                   "equity", "debt", "cash", "basic_eps", "diluted_eps",
                                   "shares_basic", "shares_diluted"]
FINANCIAL_KEYS = ["ticker", "gvkey", "link_start_date", "link_end_date", "available_date", "end_date"]


class Audit:
    def __init__(self) -> None:
        self.checks: dict[str, dict] = {}

    def check(self, name: str, condition: bool, detail: str = "") -> None:
        item = self.checks.setdefault(name, {"checked": 0, "failures": 0, "examples": []})
        item["checked"] += 1
        if not condition:
            item["failures"] += 1
            if len(item["examples"]) < 5:
                item["examples"].append(detail)


def _day(value: Any, fallback: int | None = None) -> int:
    if value is None or pd.isna(value):
        if fallback is None:
            raise ValueError("missing interval date")
        return fallback
    if isinstance(value, datetime):
        return value.date().toordinal()
    if isinstance(value, date):
        return value.toordinal()
    text = str(value).strip()
    try:
        parsed = date.fromisoformat(text) if len(text) == 10 else datetime.fromisoformat(text).date()
    except ValueError as exc:
        raise ValueError(f"invalid interval date {text!r}") from exc
    return parsed.toordinal()


def _cusip(value: Any) -> str | None:
    """Independent structural check; the ninth check digit is not recomputed."""
    if not isinstance(value, str):
        return None
    text = value.strip().upper()
    if len(text) == 9 and text[-1] in "0123456789":
        text = text[:-1]
    if len(text) != 8 or any(c not in "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ*@#" for c in text):
        return None
    return None if text in ("00000000", "99999999") else text


def _identifier(value: Any, width: int = 0) -> str:
    if value is None or pd.isna(value):
        raise ValueError("missing identifier")
    text = str(value).strip()
    if text.endswith(".0"):
        text = text[:-2]
    if not text.isascii() or not text.isdecimal() or int(text) <= 0:
        raise ValueError("invalid integer identifier")
    text = str(int(text)).zfill(width)
    if width and len(text) != width:
        raise ValueError("invalid identifier width")
    return text


def _iid(value: Any) -> str:
    if value is None or pd.isna(value):
        raise ValueError("missing IID")
    text = str(value).strip().upper()
    if text.endswith(".0"):
        text = text[:-2]
    if not re.fullmatch("[0-9A-Z]+", text):
        raise ValueError("invalid IID")
    return text.zfill(2)


def _position(value: Any, length: int) -> int:
    position = int(value)
    if float(value) != position or not 0 <= position < length:
        raise ValueError("source row position is invalid")
    return position


def _union(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    result: list[tuple[int, int]] = []
    for begin, end in sorted(intervals):
        if result and begin <= result[-1][1] + 1:
            result[-1] = (result[-1][0], max(result[-1][1], end))
        else:
            result.append((begin, end))
    return result


def _overlap(left: list[tuple[int, int]], right: list[tuple[int, int]]) -> bool:
    i = j = 0
    while i < len(left) and j < len(right):
        if left[i][0] <= right[j][1] and right[j][0] <= left[i][1]:
            return True
        if left[i][1] < right[j][1]:
            i += 1
        else:
            j += 1
    return False


def _intervals(frame: pd.DataFrame, audit: Audit, label: str, first: int, last: int) -> dict:
    grouped: dict[tuple[str, str], list[tuple[int, int]]] = defaultdict(list)
    for position, row in enumerate(frame.to_dict("records")):
        try:
            key = (_identifier(row["ticker"]), _identifier(row["gvkey"], 6))
            begin, end = _day(row["link_start_date"]), _day(row["link_end_date"])
            audit.check(f"{label}_intervals", first <= begin <= end <= last, f"row {position}: outside requested window or inverted")
            grouped[key].append((begin, end))
        except (ValueError, TypeError, KeyError, OverflowError) as exc:
            audit.check(f"{label}_intervals", False, f"row {position}: {exc}")
    return grouped


def _check_links(links: pd.DataFrame, candidates: pd.DataFrame, crsp: pd.DataFrame,
                 comp: pd.DataFrame, summary: dict, audit: Audit) -> dict:
    first, last = _day(summary["start"]), _day(summary["end"])
    audit.check("requested_window", first <= last, "invalid audit start/end")
    allowed = {"accepted", "ambiguous_company", "unmatched", "invalid_cusip"}
    audit.check("candidate_status", candidates["status"].isin(allowed).all(), "unrecognized or missing candidate status")
    selected = candidates.loc[candidates["status"].isin(["accepted", "ambiguous_company"])]
    sources = (crsp.to_dict("records"), comp.to_dict("records"))
    for position, row in selected.iterrows():
        label = f"candidate {position} ({row['status']})"
        try:
            left = sources[0][_position(row["crsp_row_id"], len(sources[0]))]
            right = sources[1][_position(row["compustat_row_id"], len(sources[1]))]
            left_cusip, right_cusip = _cusip(left["cusip"]), _cusip(right["cusip"])
            audit.check("source_cusip_identity", left_cusip is not None and left_cusip == right_cusip == row["cusip8"], label)
            audit.check("source_cusip_evidence", row["crsp_cusip"] == left["cusip"] and row["compustat_cusip"] == right["cusip"], label)
            audit.check("source_security_identity",
                        _identifier(left["permno"]) == _identifier(row["ticker"]) == _identifier(row["permno"])
                        and _identifier(right["gvkey"], 6) == _identifier(row["gvkey"], 6)
                        and _iid(right["iid"]) == _iid(row["iid"]), label)
            begin = max(first, _day(left["from_date"], first), _day(right["from_date"], first))
            end = min(last, _day(left["thru_date"], last), _day(right["thru_date"], last))
            candidate_begin, candidate_end = _day(row["candidate_start_date"]), _day(row["candidate_end_date"])
            segment_begin, segment_end = _day(row["link_start_date"]), _day(row["link_end_date"])
            audit.check("source_interval_intersection", (candidate_begin, candidate_end) == (begin, end), label)
            audit.check("candidate_segment_within_sources", begin <= segment_begin <= segment_end <= end, label)
            audit.check("candidate_link_method", row["link_method"] == "historical_cusip8_exact", label)
        except (ValueError, TypeError, KeyError, OverflowError) as exc:
            audit.check("candidate_source_evidence", False, f"{label}: {exc}")
    accepted = candidates.loc[candidates["status"].eq("accepted")]
    ambiguous = candidates.loc[candidates["status"].eq("ambiguous_company")]
    link_intervals = _intervals(links, audit, "link", first, last)
    accepted_intervals = _intervals(accepted, audit, "accepted", first, last)
    ambiguous_intervals = _intervals(ambiguous, audit, "ambiguous", first, last)
    for key in set(link_intervals) | set(accepted_intervals):
        audit.check("links_equal_accepted_evidence", _union(link_intervals[key]) == _union(accepted_intervals[key]),
                    f"PERMNO {key[0]}, GVKEY {key[1]}: link union differs from supported segments")
    by_security: dict[str, list[tuple[int, int, str]]] = defaultdict(list)
    for (ticker, company), spans in link_intervals.items():
        by_security[ticker].extend((begin, end, company) for begin, end in spans)
    for ticker, spans in by_security.items():
        latest: dict[str, int] = {}
        for begin, end, company in sorted(spans):
            audit.check("no_distinct_company_overlap", all(other == company or prior_end < begin for other, prior_end in latest.items()),
                        f"PERMNO {ticker}: overlapping companies")
            latest[company] = max(latest.get(company, 0), end)
    ambiguous_by_security: dict[str, list[tuple[int, int]]] = defaultdict(list)
    accepted_by_security: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for (ticker, _), spans in ambiguous_intervals.items():
        ambiguous_by_security[ticker].extend(spans)
    for (ticker, _), spans in accepted_intervals.items():
        accepted_by_security[ticker].extend(spans)
    for ticker in set(accepted_by_security) | set(ambiguous_by_security):
        audit.check("accepted_excludes_ambiguous_dates",
                    not _overlap(_union(accepted_by_security[ticker]), _union(ambiguous_by_security[ticker])),
                    f"PERMNO {ticker}: accepted and ambiguous intervals overlap")
    return {"links": len(links), "linked_securities": len(by_security), "candidate_segments": len(candidates),
            "candidate_status_counts": candidates["status"].value_counts().to_dict(),
            "crsp_source_rows": len(crsp), "compustat_source_rows": len(comp)}


def _flags(frame: pd.DataFrame, column: str, audit: Audit, label: str) -> np.ndarray:
    good = column in frame and frame[column].map(lambda value: isinstance(value, (bool, np.bool_))).all()
    audit.check("financial_boolean_flags", good, f"{label}.{column} must contain nonmissing booleans")
    return frame[column].to_numpy(dtype=bool) if good else np.zeros(len(frame), dtype=bool)


def _check_financials(flat: pd.DataFrame, ttm: pd.DataFrame, audit: Audit) -> dict:
    flat_bad = _flags(flat, "fundq_ambiguous", audit, "flat")
    ttm_bad = _flags(ttm, "fundq_ambiguous", audit, "ttm")
    ttm_window_bad = _flags(ttm, "ttm_fundq_ambiguous", audit, "ttm")
    for label, frame, flags, columns in [("flat_quarantine", flat, flat_bad, STATEMENT_COLUMNS),
                                        ("ttm_quarantine", ttm, ttm_bad | ttm_window_bad, FLOW_COLUMNS)]:
        values = frame.loc[flags, columns].apply(pd.to_numeric, errors="raise").to_numpy(dtype=float)
        audit.check(label, not np.isfinite(values).any(), "quarantined observations contain finite statements/flows")
    ordered = []
    for label, frame in [("flat", flat), ("ttm", ttm)]:
        frame = frame.copy()
        for col in FINANCIAL_KEYS[2:]:
            frame[col] = pd.to_datetime(frame[col], errors="raise")
        audit.check("financial_row_identity", not frame.duplicated(FINANCIAL_KEYS).any(), f"duplicate {label} financial key")
        ordered.append(frame.sort_values(FINANCIAL_KEYS).reset_index(drop=True))
    flat_sorted, ttm_sorted = ordered
    same_rows = flat_sorted[FINANCIAL_KEYS].equals(ttm_sorted[FINANCIAL_KEYS])
    audit.check("flat_ttm_row_alignment", same_rows, "flat and TTM company/segment/report identities differ")
    if same_rows:
        audit.check("flat_ttm_quarantine_alignment",
                    flat_sorted["fundq_ambiguous"].equals(ttm_sorted["fundq_ambiguous"]), "TTM changed source quarantine flags")
        expected = pd.Series(False, index=flat_sorted.index)
        groups = FINANCIAL_KEYS[:4]
        for _, group in flat_sorted.groupby(groups, sort=False, dropna=False):
            known: dict[pd.Timestamp, bool] = {}
            for row in group.sort_values(["available_date", "end_date"]).itertuples():
                known[row.end_date] = bool(row.fundq_ambiguous)
                latest = sorted(end for end in known if end <= row.end_date)[-4:]
                expected.loc[row.Index] = any(known[end] for end in latest)
        audit.check("ttm_quarantine_window", np.array_equal(expected.to_numpy(), ttm_sorted["ttm_fundq_ambiguous"].to_numpy()),
                    "TTM flags do not preserve ambiguity across the latest four known periods")
    return {"financial_rows_flat": len(flat), "financial_rows_ttm": len(ttm),
            "flat_quarantine_rows": int(flat_bad.sum()), "ttm_quarantine_window_rows": int(ttm_window_bad.sum())}


def audit_historical_outputs(out_dir: str | Path) -> dict:
    out = Path(out_dir)
    audit = Audit()
    counts: dict = {}
    try:
        summary = json.loads((out / "pipeline_summary.json").read_text())
        audit_dir = out / "fundamental_link_audit"
        link_summary = json.loads((audit_dir / "summary.json").read_text())
        policy = summary["data_policy"]
        audit.check("crsp_source", policy.get("source") == "crsp_wrds", "source must be crsp_wrds")
        audit.check("historical_link_policy", policy.get("fundamentals_link_method") == link_summary.get("method") == "historical_cusip",
                    "pipeline and link audit must identify independent historical_cusip links")
        audit.check("market_cap_policy", policy.get("bottom_market_cap_fraction") == 0.20, "bottom market-cap exclusion must remain 20%")
        names = pd.read_csv(out / "factor_names.csv")["factor"].tolist()
        kept = summary.get("kept_fundamental_factors", [])
        audit.check("full_fundamental_model", bool(kept) and set(kept).issubset(names)
                    and summary.get("n_fundamental_factors_kept") == len(kept), "no consistent retained fundamental factors")
        frames = {name: pd.read_parquet(audit_dir / f"{name}.parquet")
                  for name in ["links", "candidates", "crsp_history", "compustat_history"]}
        audit.check("nonempty_historical_links", not frames["links"].empty, "no accepted links")
        counts.update(_check_links(frames["links"], frames["candidates"], frames["crsp_history"],
                                  frames["compustat_history"], link_summary, audit))
        flat, ttm = (pd.read_parquet(out / f"financials_{name}.parquet") for name in ["flat", "ttm"])
        audit.check("nonempty_financials", not flat.empty and not ttm.empty, "full model requires quarterly and TTM financials")
        counts.update(_check_financials(flat, ttm, audit))
        audit.check("summary_financial_counts", summary.get("n_financial_rows_flat") == len(flat)
                    and summary.get("n_financial_rows_model") == len(ttm), "financial row counts disagree with pipeline summary")
    except (OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError) as exc:
        audit.check("readable_complete_outputs", False, f"{type(exc).__name__}: {exc}")
    return {"passed": all(item["failures"] == 0 for item in audit.checks.values()),
            "output_directory": str(out.resolve()), "audited_at_utc": datetime.now(timezone.utc).isoformat(),
            "scope": "Saved-source consistency; independent historical links are not licensed CCM. No network or daily matrix rebuild.",
            "counts": counts, "checks": audit.checks}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out_dir", nargs="?", default="data/processed_crsp")
    parser.add_argument("--write-json", type=Path, help="Optionally save the audit result to this path")
    args = parser.parse_args(argv)
    result = audit_historical_outputs(args.out_dir)
    if args.write_json:
        args.write_json.parent.mkdir(parents=True, exist_ok=True)
        args.write_json.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("PASS" if result["passed"] else "FAIL", "historical links and fundamental quarantine audit")
    print(json.dumps(result["counts"], sort_keys=True))
    for name, check in result["checks"].items():
        if check["failures"]:
            print(f"FAIL {name}: {check['failures']}/{check['checked']}; " + "; ".join(check["examples"]))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
