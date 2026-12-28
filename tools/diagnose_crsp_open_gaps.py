"""Collect read-only WRDS source evidence for already diagnosed missing exits.

Only writes an isolated audit directory; never alters model or execution inputs.
Authentication uses WRDSClient's standard libpq credential handling.
"""
from __future__ import annotations

import argparse
from html import escape
import json
from datetime import datetime, timezone
from pathlib import Path
import sys

import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from factor_pipeline.wrds_client import WRDSClient


def collect(username: str | None, output: Path) -> None:
    gaps = pd.read_csv(ROOT / "data/comparison_previous_vs_crsp/missing_exit_diagnostics.csv")
    targets = gaps[["ticker", "planned_exit_date"]].drop_duplicates()
    params = {}
    values = []
    for index, row in enumerate(targets.itertuples(index=False)):
        params[f"p{index}"] = int(row.ticker)
        params[f"d{index}"] = str(row.planned_exit_date)
        values.append(f"(%(p{index})s::integer, %(d{index})s::date)")
    cte = "WITH wanted(permno, target_date) AS (VALUES " + ",".join(values) + ") "
    output.mkdir(parents=True, exist_ok=True)
    manifest = {"queried_at_utc": datetime.now(timezone.utc).isoformat(),
                "target_positions": len(gaps), "unique_targets": len(targets),
                "production_data_changed": False, "tables": {}}
    with WRDSClient(wrds_username=username, use_cache=False, connect_timeout=30) as client:
        tables = ["crsp.stkdlysecuritydata", "crsp.stksecurityinfohist", "crsp.stkdelists"]
        schemas = {table: sorted(client.columns(table)) for table in tables}
        (output / "schemas.json").write_text(json.dumps(schemas, indent=2) + "\n")
        queries = {
            "daily_source": cte + """SELECT w.permno AS requested_permno, w.target_date, p.*
                FROM wanted w LEFT JOIN crsp.stkdlysecuritydata p
                  ON p.permno = w.permno
                 AND p.dlycaldt BETWEEN w.target_date - 7 AND w.target_date + 7
                ORDER BY w.permno, w.target_date, p.dlycaldt""",
            "security_history": cte + """SELECT w.permno AS requested_permno, w.target_date, h.*
                FROM wanted w LEFT JOIN crsp.stksecurityinfohist h
                  ON h.permno = w.permno AND h.secinfostartdt <= w.target_date
                 AND (h.secinfoenddt IS NULL OR h.secinfoenddt >= w.target_date)
                ORDER BY w.permno, w.target_date, h.secinfostartdt""",
            "delistings": cte + """SELECT w.permno AS requested_permno, w.target_date, d.*
                FROM wanted w LEFT JOIN crsp.stkdelists d ON d.permno = w.permno
                ORDER BY w.permno, w.target_date""",
        }
        for name, sql in queries.items():
            frame = client.query(sql, params)
            frame.to_parquet(output / f"{name}.parquet", index=False)
            frame.to_csv(output / f"{name}.csv", index=False)
            manifest["tables"][name] = {"rows": len(frame), "columns": list(frame.columns)}
            print(f"Saved {name}: {len(frame)} rows", flush=True)
    (output / "collection_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def summarize(output: Path) -> None:
    gaps = pd.read_csv(ROOT / "data/comparison_previous_vs_crsp/missing_exit_diagnostics.csv")
    daily = pd.read_parquet(output / "daily_source.parquet")
    history = pd.read_parquet(output / "security_history.parquet")
    daily = daily.loc[pd.to_datetime(daily.target_date).eq(pd.to_datetime(daily.dlycaldt))].copy()
    keys = ["requested_permno", "target_date"]
    for frame in (daily, history):
        frame["target_date"] = pd.to_datetime(frame.target_date).dt.strftime("%Y-%m-%d")
        assert not frame.duplicated(keys).any()
    gaps["requested_permno"] = gaps.ticker.astype(int)
    gaps["target_date"] = gaps.planned_exit_date
    result = gaps.merge(daily, on=keys, how="left", validate="one_to_one", indicator=True)
    assert result._merge.eq("both").all()
    result = result.drop(columns="_merge")
    histcols = keys + ["ticker", "issuernm", "securitytype", "securitysubtype", "siccd", "tradingstatusflg"]
    result = result.merge(history[histcols].rename(columns={"ticker": "historical_symbol"}),
                          on=keys, how="left", validate="one_to_one")
    assert result.dlyopen.isna().all()
    assert result.dlyclose.isna().all()
    assert result.dlydelflg.eq("N").all()
    assert result.source_exit_dlycumfacpr.gt(0).all()
    assert np.allclose(result.dlyprc.to_numpy(dtype=float, na_value=np.nan),
                       result.source_exit_raw_close.to_numpy(dtype=float), equal_nan=True)
    quote = result.dlyprcflg.eq("BA")
    assert np.allclose(result.loc[quote, "dlyprc"].astype(float),
                       (result.loc[quote, "dlybid"].astype(float) + result.loc[quote, "dlyask"].astype(float)) / 2)
    result["diagnosis"] = result.dlyprcflg.map({
        "BA": "Bid/ask midpoint available; no recorded trade OHLC",
        "SU": "Suspension recorded by CRSP price and historical trading-status flags",
        "MP": "CRSP missing-price flag; consult external halt evidence",
    }).fillna("Unclassified source condition")
    evidence_path = output / "halt_event_sources.json"
    evidence = json.loads(evidence_path.read_text()) if evidence_path.exists() else []
    if isinstance(evidence, dict):
        evidence = evidence.get("events", [])
    event_lookup = {(int(e["permno"]), e["date"]): e for e in evidence}
    for name in ("event_reason", "event_source_url", "event_source_title"):
        result[name] = ""
    result["external_halt_confirmed"] = False
    for index, row in result.iterrows():
        event = event_lookup.get((int(row.requested_permno), row.target_date))
        if event:
            result.at[index, "external_halt_confirmed"] = bool(event.get("confirmed_halt", False))
            if row.dlyprcflg == "MP" and event.get("confirmed_halt", False):
                result.at[index, "diagnosis"] = "CRSP missing-price flag; halt independently confirmed by issuer"
            for dest, source in [("event_reason", "reason"), ("event_source_url", "source_url"),
                                 ("event_source_title", "source_title")]:
                result.at[index, dest] = event.get(source, "")
    result.to_csv(output / "classified_missing_exits.csv", index=False)
    summary = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "positions": len(result), "unique_securities": int(result.requested_permno.nunique()),
        "source_price_flag_counts": {str(k): int(v) for k, v in result.dlyprcflg.value_counts().items()},
        "source_trading_status_counts": {str(k): int(v) for k, v in result.tradingstatusflg.value_counts().items()},
        "all_queried_source_opens_missing": True, "all_trade_closes_missing": True,
        "all_quote_prices_equal_bid_ask_midpoint": True,
        "quote_case_zero_volume": int((quote & result.dlyvol.eq(0)).sum()),
        "quote_case_volume_1_to_99": int((quote & result.dlyvol.between(1, 99)).sum()),
        "quote_case_volume_100_to_999": int((quote & result.dlyvol.between(100, 999)).sum()),
        "quote_case_volume_at_least_1000": int((quote & result.dlyvol.ge(1000)).sum()),
        "quote_case_security_types": {str(k): int(v) for k, v in result.loc[quote, "securitysubtype"].value_counts().items()},
        "external_event_sources": len(evidence),
        "externally_confirmed_halt_or_suspension_positions": int(result.external_halt_confirmed.sum()),
        "unresolved_missing_price_positions": int((result.dlyprcflg.eq("MP") & ~result.external_halt_confirmed).sum()),
        "source_interpretation": "DlyPrc BA is a quote midpoint, not DlyClose or an opening execution price. Positive daily volume does not establish an opening execution; the daily source does not identify individual trade conditions.",
        "filter_interpretation": "The existing liquidity rule uses signal-day dollar volume. A one-day volume spike can pass while surrounding days remain illiquid. Market capitalization and a $5 price floor do not guarantee trading liquidity.",
        "forecast": {"method": "ewma", "lookback": 20, "half_life": 20, "changed": False},
        "production_data_changed": False, "backtest_completed": False,
        "crsp_flag_reference": "https://www.crsp.org/wp-content/uploads/appendix/FlagType_PC.html",
    }
    (output / "diagnosis_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    show = result[["target_date", "historical_symbol", "requested_permno", "dlyprcflg", "tradingstatusflg",
                   "dlyvol", "dlyprc", "diagnosis", "event_reason"]]
    source_links = "".join(f'<li>{escape(str(e.get("historical_symbol", e["permno"])))} '
                           f'{escape(e["date"])}: <a href="{escape(e.get("source_url", ""), quote=True)}">'
                           f'{escape(e.get("source_title", "Source"))}</a></li>' for e in evidence)
    report = f'''<!doctype html><html lang="en"><meta charset="utf-8">
<title>CRSP missing opening-price investigation</title>
<style>body{{font:16px/1.5 system-ui,sans-serif;color:#202c3b;max-width:1400px;margin:40px auto;padding:0 24px}}
h1,h2{{line-height:1.2}}table{{border-collapse:collapse;font-size:13px;width:100%}}th,td{{padding:8px;border:1px solid #d5dce3;text-align:left}}th{{background:#edf2f7}}.note{{background:#eef5fb;padding:18px}}a{{color:#145ba0}}</style>
<h1>Why the CRSP opening prices are missing</h1>
<p>Investigated {len(result)} held-position exit dates across {result.requested_permno.nunique()} securities.
Fresh WRDS queries confirm the opening-price fields are missing in the source. The source rows exist and the adjustment factors are valid.</p>
<ul><li><strong>{int(quote.sum())} bid/ask-midpoint cases:</strong> CRSP records BA, no trade open/high/low/close,
and an end-of-day price equal to the bid/ask midpoint. Of these, {summary['quote_case_zero_volume']} record zero volume,
{summary['quote_case_volume_1_to_99']} record 1–99 shares, {summary['quote_case_volume_100_to_999']} record 100–999 shares,
and {summary['quote_case_volume_at_least_1000']} record at least 1,000 shares. These are recorded-share counts, not hundreds of shares.</li>
<li><strong>{int(result.dlyprcflg.eq('SU').sum())} suspension cases:</strong> daily price flag SU and date-valid trading status S.</li>
<li><strong>{int(result.dlyprcflg.eq('MP').sum())} missing-price cases:</strong> GH on 2024-05-23 and ZVRA on 2024-08-02.
Guardant's issuer announcement confirms the GH halt. The ZVRA cause remains unconfirmed; its FDA meeting alone does not establish a halt.</li></ul>
<p class="note"><strong>Correction to the earlier diagnosis:</strong> the 118 values previously described as available closing prices
are bid/ask midpoints, not recorded closing trades. Substituting them for missing opening trades would change the execution assumption.</p>
<h2>Why the filters admitted these positions</h2><p>The liquidity screen checks dollar volume on the signal date only.
It does not require sustained liquidity. Excluding the bottom 20% by market capitalization and requiring a $5 price
does not prevent thin trading or future suspensions. The existing broad Nasdaq universe also includes funds and acquisition companies.</p>
<h2>Scope and limits</h2><p>No forecast, universe, price, position or missing-exit policy was changed. The 20-day EWMA remains unchanged.
No new portfolio return or Sharpe was produced. Positive volume in a BA row does not identify its individual trade conditions;
the daily file alone cannot prove whether a qualifying opening trade existed elsewhere.</p>
<p><a href="{summary['crsp_flag_reference']}">Official CRSP price-flag definitions</a> ·
<a href="classified_missing_exits.csv">Download per-position evidence</a> ·
<a href="diagnosis_summary.json">Machine-readable summary</a></p>
<h2>External event evidence</h2><ul>{source_links}</ul>
<h2>All affected exit dates</h2>{show.to_html(index=False, na_rep='Missing', escape=True)}</html>'''
    (output / "diagnosis.html").write_text(report)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wrds-username", default=None)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "data/comparison_previous_vs_crsp/open_gap_investigation")
    parser.add_argument("--summarize-only", action="store_true", help="Use saved source evidence without network access")
    args = parser.parse_args()
    try:
        if not args.summarize_only:
            collect(args.wrds_username, args.output)
        summarize(args.output)
    except RuntimeError as error:
        # WRDSClient supplies only sanitized connection/query failure messages.
        print(str(error), file=sys.stderr)
        raise SystemExit(1) from None
