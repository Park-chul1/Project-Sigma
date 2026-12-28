from __future__ import annotations

"""Independent security-level CRSP/Compustat links from historical CUSIPs.

This implements exact CUSIP8 matching during the intersection of both sources'
identifier validity intervals. It is a derived link, not the vendor CCM table.
Primary-share selection and company-name/ticker guessing are not performed.

WRDS describes this historical-identifier approach here:
https://wrds-www.wharton.upenn.edu/pages/wrds-research/database-linking-matrix/using-compustat-historical-identifier-notebook/
"""

from collections import defaultdict
from datetime import date, datetime
import re
from typing import Any

import pandas as pd


LINK_METHOD = "historical_cusip8_exact"
LINK_COLUMNS = ["ticker", "gvkey", "link_start_date", "link_end_date"]
AUDIT_COLUMNS = [
    "status", "link_method", "permno", "ticker", "gvkey", "iid", "cusip8",
    "crsp_row_id", "compustat_row_id", "crsp_cusip", "compustat_cusip",
    "crsp_from_date", "crsp_thru_date", "compustat_from_date", "compustat_thru_date",
    "candidate_start_date", "candidate_end_date", "link_start_date", "link_end_date",
]


def _date(value: Any, default: date | None = None) -> date:
    if value is None or pd.isna(value):
        if default is None:
            raise ValueError("A valid requested start and end date is required.")
        return default
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    text = str(value).strip()
    try:
        # Python dates preserve Compustat's year-2900 open-ended sentinel;
        # coercing that date with pandas first would silently turn it into NaT.
        return date.fromisoformat(text) if len(text) == 10 else datetime.fromisoformat(text).date()
    except (TypeError, ValueError):
        raise ValueError("Historical identifier interval contains an invalid date.") from None


def _cusip8(value: Any) -> str | None:
    # Do not pad numeric/truncated values: a lost leading zero changes identity.
    if not isinstance(value, str):
        return None
    text = value.strip().upper()
    if len(text) == 9:
        if not text[-1].isdigit():
            return None
        text = text[:8]  # CUSIP9's final character is its check digit.
    if not re.fullmatch(r"[0-9A-Z*@#]{8}", text) or text in {"00000000", "99999999"}:
        return None
    return text


def _integer_identifier(value: Any, label: str) -> str:
    if value is None or pd.isna(value):
        raise ValueError(f"Historical identifier history contains a missing {label}.")
    text = re.sub(r"\.0$", "", str(value).strip())
    if not re.fullmatch(r"[0-9]+", text) or int(text) <= 0:
        raise ValueError(f"Historical identifier history contains an invalid {label}.")
    return str(int(text))


def _history(frame: pd.DataFrame, source: str, first: date, last: date) -> pd.DataFrame:
    identifiers = {"permno"} if source == "crsp" else {"gvkey", "iid"}
    required = identifiers | {"cusip", "from_date", "thru_date"}
    missing = required - set(frame.columns)
    if missing and not frame.empty:
        raise ValueError(f"{source} historical identifiers are missing columns: {', '.join(sorted(missing))}.")
    rows = []
    for position, row in enumerate(frame.to_dict("records")):
        begin = _date(row["from_date"], first)
        finish = _date(row["thru_date"], last)
        if begin > finish:
            raise ValueError(f"{source} historical identifiers contain an inverted interval.")
        begin, finish = max(first, begin), min(last, finish)
        if begin > finish:
            continue
        normalized = {
            "cusip8": _cusip8(row["cusip"]),
            f"{source}_cusip": row["cusip"],
            f"{source}_row_id": position,
            f"{source}_from_date": str(row["from_date"]),
            f"{source}_thru_date": str(row["thru_date"]),
            f"_{source}_start": begin.toordinal(),
            f"_{source}_end": finish.toordinal(),
        }
        if source == "crsp":
            normalized["ticker"] = _integer_identifier(row["permno"], "PERMNO")
            normalized["permno"] = int(normalized["ticker"])
        else:
            gvkey = _integer_identifier(row["gvkey"], "GVKEY").zfill(6)
            if len(gvkey) != 6:
                raise ValueError("Compustat historical identifiers contain an invalid GVKEY.")
            if row["iid"] is None or pd.isna(row["iid"]):
                raise ValueError("Compustat historical identifiers contain a missing IID.")
            iid = re.sub(r"\.0$", "", str(row["iid"]).strip().upper())
            if not re.fullmatch(r"[0-9A-Z]+", iid):
                raise ValueError("Compustat historical identifiers contain an invalid IID.")
            normalized.update(gvkey=gvkey, iid=iid.zfill(2))
        rows.append(normalized)
    columns = ["cusip8", f"{source}_cusip", f"{source}_row_id", f"{source}_from_date",
               f"{source}_thru_date", f"_{source}_start", f"_{source}_end"]
    columns += ["ticker", "permno"] if source == "crsp" else ["gvkey", "iid"]
    return pd.DataFrame(rows, columns=columns)


def _timestamp(ordinal: int) -> pd.Timestamp:
    return pd.Timestamp(date.fromordinal(ordinal))


def _evidence(row: dict, status: str, begin: int, finish: int) -> dict:
    out = {key: value for key, value in row.items() if not key.startswith("_")}
    out.update(status=status, link_method=LINK_METHOD,
               link_start_date=_timestamp(begin), link_end_date=_timestamp(finish))
    return out


def _coalesce_links(rows: list[dict]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=LINK_COLUMNS)
    accepted = pd.DataFrame(rows).drop_duplicates().sort_values(["ticker", "gvkey", "_start", "_end"])
    merged = []
    for (ticker, gvkey), group in accepted.groupby(["ticker", "gvkey"], sort=False):
        begin = finish = None
        for row in group.to_dict("records"):
            if finish is not None and row["_start"] <= finish + 1:
                finish = max(finish, row["_end"])
            else:
                if finish is not None:
                    merged.append([ticker, gvkey, _timestamp(begin), _timestamp(finish)])
                begin, finish = row["_start"], row["_end"]
        merged.append([ticker, gvkey, _timestamp(begin), _timestamp(finish)])
    return pd.DataFrame(merged, columns=LINK_COLUMNS).sort_values(["ticker", "link_start_date"]).reset_index(drop=True)


def build_historical_cusip_links(
    crsp_history: pd.DataFrame, compustat_history: pd.DataFrame, start: Any, end: Any,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return usable company links and an interval-level evidence/audit frame.

    Inputs use ``cusip, from_date, thru_date`` plus ``permno`` (CRSP) or
    ``gvkey, iid`` (Compustat). Dates are inclusive; null bounds are open.
    Validity is clipped to the requested window, including out-of-pandas-range
    source end dates such as 2900-01-01. CUSIP8 and CUSIP9 strings are accepted;
    the latter loses only its final check digit, which is not revalidated.

    Overlapping matches to distinct GVKEYs are quarantined only for their
    conflicting dates. Same-company matches may coalesce across a CUSIP/IID
    change, with every original issue-level observation retained in the audit.
    Multiple PERMNO share classes remain separate. Neither primary status nor
    current symbols select a company when historical evidence is ambiguous.

    Audit ``status`` is accepted, ambiguous_company, unmatched, or invalid_cusip.
    Unmatched intervals include gaps in otherwise partially matched histories.
    """
    first, last = _date(start), _date(end)
    if first > last:
        raise ValueError("start must not be after end")
    # Output dates must be representable in the downstream pandas pipeline.
    pd.Timestamp(first).as_unit("ns")
    pd.Timestamp(last).as_unit("ns")
    crsp = _history(crsp_history, "crsp", first, last)
    comp = _history(compustat_history, "compustat", first, last)
    candidates = crsp.loc[crsp["cusip8"].notna()].merge(
        comp.loc[comp["cusip8"].notna()], on="cusip8", how="inner", validate="many_to_many")
    if not candidates.empty:
        candidates["_start"] = candidates[["_crsp_start", "_compustat_start"]].max(axis=1)
        candidates["_end"] = candidates[["_crsp_end", "_compustat_end"]].min(axis=1)
        candidates = candidates.loc[candidates["_start"].le(candidates["_end"])].copy()

    audit_rows: list[dict] = []
    link_rows: list[dict] = []
    covered: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for ticker, group in candidates.groupby("ticker", sort=False):
        records = group.to_dict("records")
        changes: dict[int, dict[str, set[int]]] = defaultdict(lambda: {"add": set(), "remove": set()})
        for i, row in enumerate(records):
            changes[row["_start"]]["add"].add(i)
            changes[row["_end"] + 1]["remove"].add(i)
            row["candidate_start_date"] = _timestamp(row["_start"])
            row["candidate_end_date"] = _timestamp(row["_end"])
        boundaries = sorted(changes)
        active: set[int] = set()
        for begin, next_begin in zip(boundaries, boundaries[1:]):
            active.difference_update(changes[begin]["remove"])
            active.update(changes[begin]["add"])
            if not active:
                continue
            companies = {records[i]["gvkey"] for i in active}
            status = "accepted" if len(companies) == 1 else "ambiguous_company"
            finish = next_begin - 1
            if status == "accepted":
                link_rows.append({"ticker": ticker, "gvkey": next(iter(companies)), "_start": begin, "_end": finish})
            for i in sorted(active):
                row = records[i]
                audit_rows.append(_evidence(row, status, begin, finish))
                covered[row["crsp_row_id"]].append((begin, finish))

    for row in crsp.to_dict("records"):
        # Complement the union of all candidate evidence, so partial matches
        # report their unsupported dates rather than merely a matched flag.
        cursor = row["_crsp_start"]
        status = "invalid_cusip" if row["cusip8"] is None else "unmatched"
        for begin, finish in sorted(covered[row["crsp_row_id"]]):
            if cursor < begin:
                audit_rows.append(_evidence(row, status, cursor, begin - 1))
            cursor = max(cursor, finish + 1)
        if cursor <= row["_crsp_end"]:
            audit_rows.append(_evidence(row, status, cursor, row["_crsp_end"]))

    links = _coalesce_links(link_rows)
    links.attrs["link_method"] = LINK_METHOD
    audit = pd.DataFrame(audit_rows).reindex(columns=AUDIT_COLUMNS)
    if not audit.empty:
        audit = audit.sort_values(["ticker", "link_start_date", "status", "gvkey", "iid"], na_position="last").reset_index(drop=True)
    audit.attrs["link_method"] = LINK_METHOD
    audit.attrs["invalid_compustat_cusip_rows"] = int(comp["cusip8"].isna().sum())
    audit.attrs["invalid_crsp_cusip_rows"] = int(crsp["cusip8"].isna().sum())
    return links, audit
