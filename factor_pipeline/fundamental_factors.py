from __future__ import annotations

from collections.abc import Iterable
import numpy as np
import pandas as pd

META_COLS = {
    "ticker",
    "gvkey",
    "permno",
    "iid",
    "link_start_date",
    "link_end_date",
    "symbol",
    "source",
    "start_date",
    "end_date",
    "filing_date",
    "available_date",
    "availability_source",
    "timeframe",
    "source_timeframe",
    "fiscal_period",
    "fiscal_year",
    "ttm_quarters_available",
    "fundq_ambiguous",
    "ttm_fundq_ambiguous",
    "ttm_incomplete",
    "ttm_update_end_date",
    "ttm_anchor_available_date",
    "ttm_anchor_availability_source",
}

TTM_FLOW_COLS = [
    "revenues",
    "cost_of_revenue",
    "gross_profit",
    "operating_income",
    "net_income",
    "operating_cash_flow",
    "capex",
]


def _deep_get_value(d: dict, statement: str, names: Iterable[str]) -> float:
    stmt = (d or {}).get(statement, {}) or {}
    for name in names:
        node = stmt.get(name)
        if isinstance(node, dict) and "value" in node:
            try:
                return float(node["value"])
            except Exception:
                return np.nan
    return np.nan


def flatten_financial_record(row: pd.Series | dict, lag_days: int = 60) -> dict:
    r = dict(row)
    fin = r.get("financials", {}) or {}
    ticker = r.get("ticker")
    if ticker is None and isinstance(r.get("tickers"), list) and r.get("tickers"):
        ticker = r.get("tickers")[0]
    end_date = pd.to_datetime(r.get("end_date"), errors="coerce")
    filing_date = pd.to_datetime(r.get("filing_date"), errors="coerce")
    if pd.isna(filing_date):
        available_date = end_date + pd.Timedelta(days=lag_days)
        source = "end_date_plus_lag"
    else:
        available_date = filing_date
        source = "filing_date"

    out = {
        "ticker": ticker,
        "start_date": pd.to_datetime(r.get("start_date"), errors="coerce"),
        "end_date": end_date,
        "filing_date": filing_date,
        "available_date": available_date,
        "availability_source": source,
        "timeframe": r.get("timeframe"),
        "fiscal_period": r.get("fiscal_period"),
        "fiscal_year": r.get("fiscal_year"),
    }
    BS = "balance_sheet"; IS = "income_statement"; CF = "cash_flow_statement"; CI = "comprehensive_income"
    out.update({
        "assets": _deep_get_value(fin, BS, ["assets"]),
        "current_assets": _deep_get_value(fin, BS, ["current_assets"]),
        "liabilities": _deep_get_value(fin, BS, ["liabilities"]),
        "current_liabilities": _deep_get_value(fin, BS, ["current_liabilities"]),
        "equity": _deep_get_value(fin, BS, ["equity", "stockholders_equity", "equity_attributable_to_parent"]),
        "debt": _deep_get_value(fin, BS, ["long_term_debt", "debt", "liabilities_noncurrent"]),
        "cash": _deep_get_value(fin, BS, ["cash", "cash_and_cash_equivalents", "cash_and_cash_equivalents_at_carrying_value"]),
        "revenues": _deep_get_value(fin, IS, ["revenues", "sales", "net_sales"]),
        "cost_of_revenue": _deep_get_value(fin, IS, ["cost_of_revenue"]),
        "gross_profit": _deep_get_value(fin, IS, ["gross_profit"]),
        "operating_income": _deep_get_value(fin, IS, ["operating_income_loss", "operating_income"]),
        "net_income": _deep_get_value(fin, IS, ["net_income_loss", "net_income_loss_attributable_to_parent"]),
        "basic_eps": _deep_get_value(fin, IS, ["basic_earnings_per_share", "basic_earnings_per_share_continuing_operations"]),
        "diluted_eps": _deep_get_value(fin, IS, ["diluted_earnings_per_share", "diluted_earnings_per_share_continuing_operations"]),
        "shares_basic": _deep_get_value(fin, IS, ["basic_average_shares", "weighted_average_shares_outstanding_basic"]),
        "shares_diluted": _deep_get_value(fin, IS, ["diluted_average_shares", "weighted_average_shares_outstanding_diluted"]),
        "operating_cash_flow": _deep_get_value(fin, CF, ["net_cash_flow_from_operating_activities", "net_cash_flow_from_operating_activities_continuing"]),
        "capex": _deep_get_value(fin, CF, [
            "capital_expenditure",
            "capital_expenditures",
            "payments_to_acquire_property_plant_and_equipment",
            "payments_to_acquire_productive_assets",
            "payments_to_acquire_businesses_and_property_plant_and_equipment",
        ]),
        "free_cash_flow": np.nan,
    })
    if np.isfinite(out["operating_cash_flow"]) and np.isfinite(out["capex"]):
        out["free_cash_flow"] = out["operating_cash_flow"] - abs(out["capex"])
    return out


def flatten_financials(df: pd.DataFrame, lag_days: int = 60) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()
    out = pd.DataFrame([flatten_financial_record(row, lag_days) for _, row in df.iterrows()])
    out = out.dropna(subset=["ticker", "available_date"])
    out["available_date"] = pd.to_datetime(out["available_date"]).dt.normalize()
    return out.sort_values(["ticker", "available_date", "end_date"]).reset_index(drop=True)


def _sum_if_enough(values: list[float], min_count: int) -> float:
    arr = pd.to_numeric(pd.Series(values), errors="coerce").to_numpy(dtype=float)
    if np.isfinite(arr).sum() < min_count:
        return np.nan
    return float(np.nansum(arr))


def _consecutive_quarters(rows: list[pd.Series]) -> bool:
    """Require quarter adjacency and plausible quarter-end spacing.

    CRSP/Compustat rows use fiscal year and quarter. Legacy document fixtures
    without either identifier use calendar-quarter adjacency. Partially missing
    fiscal identifiers cannot be treated as verified continuity.
    """
    if len(rows) < 2:
        return True
    ends = [pd.Timestamp(row["end_date"]) for row in rows]
    if any(not 60 <= (b - a).days <= 120 for a, b in zip(ends, ends[1:])):
        return False
    labels = []
    has_fiscal = any(pd.notna(row.get("fiscal_year")) or pd.notna(row.get("fiscal_period")) for row in rows)
    for row, end in zip(rows, ends):
        if has_fiscal:
            year = pd.to_numeric(row.get("fiscal_year"), errors="coerce")
            quarter = str(row.get("fiscal_period", ""))
            if not np.isfinite(year) or quarter not in {"Q1", "Q2", "Q3", "Q4"}:
                return False
            labels.append(int(year) * 4 + int(quarter[-1]) - 1)
        else:
            labels.append(end.year * 4 + (end.month - 1) // 3)
    return all(b == a + 1 for a, b in zip(labels, labels[1:]))


def build_ttm_financials(flat: pd.DataFrame, min_quarters: int = 4) -> pd.DataFrame:
    """Build point-in-time TTM flow fields from quarterly financial rows.

    Each output row becomes available on that row's available_date. Flow fields
    such as revenues and net_income are summed over the latest four fiscal
    quarter rows known at that available_date. Balance-sheet fields remain the
    latest reported quarter values.
    """
    if flat.empty:
        return pd.DataFrame()

    data = flat.copy()
    for col in ["start_date", "end_date", "filing_date", "available_date"]:
        if col in data:
            data[col] = pd.to_datetime(data[col], errors="coerce")
    data = data.dropna(subset=["ticker", "end_date", "available_date"])
    if data.empty:
        return pd.DataFrame()

    rows: list[dict] = []
    group_cols = ["ticker"] + [c for c in ("gvkey", "link_start_date", "link_end_date") if c in data]
    for _, group in data.sort_values(["ticker", "available_date", "end_date"]).groupby(group_cols, sort=False, dropna=False):
        ticker = group["ticker"].iloc[0]
        known_by_period: dict[pd.Timestamp, pd.Series] = {}
        for _, row in group.iterrows():
            end_date = pd.Timestamp(row["end_date"]).normalize()
            known_by_period[end_date] = row

            # A delayed older-quarter release can revise the latest TTM, but
            # must never roll the current balance sheet back to that quarter.
            latest_end = max(known_by_period)
            latest = known_by_period[latest_end]
            trailing_ends = sorted(known_by_period)[-4:]
            out = latest.to_dict()
            out["ttm_update_end_date"] = end_date
            out["ttm_anchor_available_date"] = latest.get("available_date")
            out["ttm_anchor_availability_source"] = latest.get("availability_source")
            out["available_date"] = row["available_date"]
            out["availability_source"] = row.get("availability_source")
            out["ticker"] = ticker
            out["source_timeframe"] = latest.get("timeframe")
            out["timeframe"] = "ttm_from_quarterly"
            out["ttm_quarters_available"] = len(trailing_ends)
            ambiguous = any(
                pd.notna(known_by_period[period].get("fundq_ambiguous", False))
                and bool(known_by_period[period].get("fundq_ambiguous", False))
                for period in trailing_ends
            )
            out["ttm_fundq_ambiguous"] = ambiguous
            incomplete = len(trailing_ends) < min_quarters or not _consecutive_quarters(
                [known_by_period[period] for period in trailing_ends]
            )
            out["ttm_incomplete"] = incomplete

            for col in TTM_FLOW_COLS:
                values = [known_by_period[period].get(col, np.nan) for period in trailing_ends]
                out[col] = np.nan if ambiguous or incomplete else _sum_if_enough(values, min_quarters)

            if np.isfinite(out.get("operating_cash_flow", np.nan)) and np.isfinite(out.get("capex", np.nan)):
                out["free_cash_flow"] = out["operating_cash_flow"] - abs(out["capex"])
            else:
                out["free_cash_flow"] = np.nan
            rows.append(out)

    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out["available_date"] = pd.to_datetime(out["available_date"]).dt.normalize()
    return out.sort_values(["ticker", "available_date", "end_date"]).reset_index(drop=True)


def fundamentals_to_daily(flat: pd.DataFrame, dates: pd.DatetimeIndex, tickers: list[str]) -> dict[str, pd.DataFrame]:
    daily: dict[str, pd.DataFrame] = {}
    value_cols = [c for c in flat.columns if c not in META_COLS]
    if not value_cols:
        return daily
    linked = {"link_start_date", "link_end_date"}.issubset(flat.columns)
    keys = [c for c in ("gvkey", "link_start_date", "link_end_date") if c in flat]
    requested = set(tickers)
    segments_by_ticker: dict[str, list[tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]]] = {}
    for ticker, rows in flat.groupby("ticker", sort=False):
        if ticker not in requested:
            continue
        # Group once, preserving the original row and CCM-segment order for
        # duplicate report dates and overlapping effective link intervals.
        groups = rows.groupby(keys, sort=False, dropna=False) if linked else [(None, rows)]
        segments = []
        for _, segment in groups:
            valid = np.ones(len(dates), dtype=bool)
            if linked:
                first = pd.to_datetime(segment["link_start_date"].iloc[0])
                last = pd.to_datetime(segment["link_end_date"].iloc[0])
                if pd.notna(first):
                    valid &= dates >= first
                if pd.notna(last):
                    valid &= dates <= last
            ambiguous = (
                segment["fundq_ambiguous"].fillna(False).to_numpy(dtype=bool)
                if "fundq_ambiguous" in segment else np.zeros(len(segment), dtype=bool)
            )
            ttm_ambiguous = (
                segment["ttm_fundq_ambiguous"].fillna(False).to_numpy(dtype=bool)
                if "ttm_fundq_ambiguous" in segment else np.zeros(len(segment), dtype=bool)
            )
            ttm_incomplete = (
                segment["ttm_incomplete"].fillna(True).to_numpy(dtype=bool)
                if "ttm_incomplete" in segment else np.zeros(len(segment), dtype=bool)
            )
            segments.append((segment, valid, ambiguous, ambiguous | ttm_ambiguous | ttm_incomplete))
        segments_by_ticker[ticker] = segments
    flow_cols = set(TTM_FLOW_COLS) | {"free_cash_flow"}
    for col in value_cols:
        wide = pd.DataFrame(index=dates, columns=tickers, dtype=float)
        for t in tickers:
            for segment, valid, ambiguous, ttm_ambiguous in segments_by_ticker.get(t, ()):
                barrier = ttm_ambiguous if col in flow_cols else ambiguous
                if col in flow_cols and "ttm_incomplete" in segment:
                    # Even with four adjacent periods, one missing component
                    # makes THIS field's new TTM unknown. Do not carry an old
                    # fiscal window across its publication event.
                    barrier = barrier | ~np.isfinite(pd.to_numeric(segment[col], errors="coerce").to_numpy(dtype=float))
                if barrier.any():
                    # An explicit quarantine observation stops stale values
                    # at its release date. Ordinary missing rows still skip.
                    s = segment[["available_date", col]].copy()
                    s.loc[barrier, col] = np.nan
                    s = s.loc[s["available_date"].notna() & (s[col].notna() | barrier)]
                else:
                    s = segment[["available_date", col]].dropna()
                if s.empty:
                    continue
                series = s.drop_duplicates("available_date", keep="last").set_index("available_date")[col].sort_index()
                wide.loc[valid, t] = series.reindex(dates[valid], method="ffill")
        daily[col] = wide
    return daily


def build_multiclass_issuer_mask(
    financials: pd.DataFrame, dates: pd.DatetimeIndex, tickers: list[str],
    market_cap: pd.DataFrame,
) -> pd.DataFrame:
    """Quarantine known concurrent issue caps used with company-wide numerators.

    Observed NASDAQ classes are not summed into a claimed complete issuer cap.
    This detects known shared-GVKEY securities only; absent/unlisted classes,
    ADR conversion ratios and other incomplete issuer capital remain unresolved.
    A relationship is used no earlier than its first saved available_date.
    """
    result = pd.DataFrame(False, index=dates, columns=tickers)
    if financials.empty or not {"gvkey", "ticker", "available_date"}.issubset(financials):
        return result
    fields = ["gvkey", "ticker"] + [c for c in ("link_start_date", "link_end_date") if c in financials]
    links = financials.groupby(fields, dropna=False, sort=False)["available_date"].min().reset_index()
    caps = market_cap.reindex(index=dates, columns=tickers)
    for _, issuer in links.groupby("gvkey", sort=False):
        securities = [str(t) for t in issuer["ticker"].unique() if str(t) in result]
        if len(securities) < 2:
            continue
        active = pd.DataFrame(False, index=dates, columns=securities)
        for row in issuer.itertuples(index=False):
            ticker = str(row.ticker)
            if ticker not in active:
                continue
            start = pd.to_datetime(row.available_date)
            link_start = pd.to_datetime(getattr(row, "link_start_date", None))
            link_end = pd.to_datetime(getattr(row, "link_end_date", None))
            if pd.notna(link_start):
                start = max(start, link_start)
            eligible = dates >= start
            if pd.notna(link_end):
                eligible &= dates <= link_end
            active.loc[eligible, ticker] = True
        active &= np.isfinite(caps[securities]) & caps[securities].gt(0)
        duplicate = active.sum(axis=1).gt(1)
        result.loc[:, securities] |= active & duplicate.to_numpy()[:, None]
    return result


def build_fundamental_factors(
    fund: dict[str, pd.DataFrame], close: pd.DataFrame,
    market_cap: pd.DataFrame | None = None,
    multiclass_mask: pd.DataFrame | None = None,
) -> dict[str, pd.DataFrame]:
    def g(name: str) -> pd.DataFrame:
        if name in fund:
            return fund[name]
        return pd.DataFrame(index=close.index, columns=close.columns, dtype=float)
    shares = g("shares_diluted").where(np.isfinite(g("shares_diluted")), g("shares_basic"))
    market_cap = close * shares if market_cap is None else market_cap.reindex_like(close)
    enterprise_value = market_cap + g("debt") - g("cash")
    f: dict[str, pd.DataFrame] = {}
    f["earnings_yield"] = g("net_income") / market_cap
    f["book_to_market"] = g("equity") / market_cap
    f["sales_to_price"] = g("revenues") / market_cap
    f["cashflow_to_price"] = g("operating_cash_flow") / market_cap
    f["fcf_yield"] = g("free_cash_flow") / market_cap
    f["ev_to_sales"] = enterprise_value / g("revenues")
    f["ev_to_operating_income"] = enterprise_value / g("operating_income")
    f["roe"] = g("net_income") / g("equity")
    f["roa"] = g("net_income") / g("assets")
    f["gross_margin"] = g("gross_profit") / g("revenues")
    f["operating_margin"] = g("operating_income") / g("revenues")
    f["net_margin"] = g("net_income") / g("revenues")
    f["debt_to_equity"] = g("debt") / g("equity")
    f["current_ratio"] = g("current_assets") / g("current_liabilities")
    f["cash_to_assets"] = g("cash") / g("assets")
    f["asset_turnover"] = g("revenues") / g("assets")
    f["revenue_growth_252d_snapshot"] = g("revenues") / g("revenues").shift(252) - 1.0
    f["net_income_growth_252d_snapshot"] = g("net_income") / g("net_income").shift(252) - 1.0
    if multiclass_mask is not None:
        unsafe = multiclass_mask.reindex_like(close).fillna(True)
        for name in ["earnings_yield", "book_to_market", "sales_to_price", "cashflow_to_price", "fcf_yield", "ev_to_sales", "ev_to_operating_income"]:
            f[name] = f[name].mask(unsafe)
    return f
