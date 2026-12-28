"""Bounded-memory audit of the current H20 research ranking and WRDS freshness."""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from factor_pipeline.wrds_client import WRDSClient
from scripts.resume_volatility_extension import credential_environment


def probe_option_availability(output):
    """Inspect table metadata only; never scan option-price history."""
    env = credential_environment(os.environ)
    with WRDSClient(wrds_username=env["WRDS_USERNAME"], use_cache=False, connect_timeout=30) as client:
        tables = client.query("""SELECT n.nspname AS schema_name, c.relname AS table_name,
            has_table_privilege(c.oid, 'SELECT') AS can_select
            FROM pg_catalog.pg_class c JOIN pg_catalog.pg_namespace n ON n.oid=c.relnamespace
            WHERE n.nspname LIKE 'optionm%%' AND c.relkind IN ('r', 'v', 'm', 'p')
              AND (c.relname LIKE 'opprcd%%' OR c.relname LIKE 'optionnames%%'
                   OR c.relname LIKE 'secprd%%')
            ORDER BY n.nspname, c.relname DESC LIMIT 500""")
        report = {"checked_at_utc": datetime.now(timezone.utc).isoformat(),
                  "metadata": json.loads(tables.to_json(orient="records")),
                  "latest_date_probes": [],
                  "policy": "Catalog inspection; at most one indexed ORDER BY date DESC LIMIT 1 query per current-year option price table; no full chain/history download."}
        accessible = tables.loc[tables.can_select.fillna(False)]
        chosen = accessible.loc[accessible.table_name.str.contains("opprcd2026", regex=False)].head(3)
        for _, row in chosen.iterrows():
            name = row.schema_name + "." + row.table_name
            indices = client.query("""SELECT a.attname AS leading_column, am.amname AS method
                FROM pg_catalog.pg_index i
                JOIN pg_catalog.pg_class ic ON ic.oid=i.indexrelid
                JOIN pg_catalog.pg_am am ON am.oid=ic.relam
                JOIN pg_catalog.pg_attribute a ON a.attrelid=i.indrelid AND a.attnum=i.indkey[0]
                WHERE i.indrelid=to_regclass(%(table)s) AND i.indisvalid""", {"table": name})
            probe = {"table": name, "indexes": json.loads(indices.to_json(orient="records")), "max_observed_date": None}
            if ((indices.leading_column.eq("date")) & indices.method.eq("btree")).any():
                quoted = '"' + row.schema_name.replace('"', '""') + '"."' + row.table_name.replace('"', '""') + '"'
                date = client.query('SELECT date FROM ' + quoted + ' WHERE date IS NOT NULL ORDER BY date DESC LIMIT 1')
                probe["max_observed_date"] = str(date.iloc[0, 0]) if len(date) else None
                probe["status"] = "indexed_latest_date_read"
            else:
                probe["status"] = "skipped_no_leading_date_btree_index"
            report["latest_date_probes"].append(probe)
    (output / "option_data_availability.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe-wrds", action="store_true")
    parser.add_argument("--reuse-probe", action="store_true", help="Retain a previously saved freshness/metadata probe")
    parser.add_argument("--probe-option-availability", action="store_true")
    args = parser.parse_args()
    output = ROOT / "reports/volatility_2025_2026/strategy_diagnostics"
    output.mkdir(parents=True, exist_ok=True)
    if args.probe_option_availability:
        probe_option_availability(output)
        return
    rank = pd.read_csv(ROOT / "reports/volatility_2025_2026/h20/latest_research_ranking.csv").head(10)
    ids = set(rank.security)
    cutoff = pd.Timestamp(rank.date.iloc[0])
    source = ROOT / "data/processed_wrds_2019_2026"
    pieces = []
    columns = ["date", "ticker", "adj_close", "raw_close", "raw_volume", "dollar_volume", "market_cap", "ajexdi"]
    for batch in pq.ParquetFile(source / "daily_bars.parquet").iter_batches(batch_size=32768, columns=columns):
        part = batch.to_pandas()
        part = part.loc[part.ticker.isin(ids) & part.date.ge(cutoff - pd.Timedelta(days=100))]
        if len(part):
            pieces.append(part)
    bars = pd.concat(pieces, ignore_index=True)
    metadata = pd.read_csv(source / "tickers.csv", dtype=str).set_index("ticker")
    details = []
    for _, r in rank.iterrows():
        s = bars.loc[bars.ticker.eq(r.security)].sort_values("date")
        last = s.iloc[-1]
        recent = s.tail(21)
        returns = np.log(recent.adj_close).diff().iloc[1:]
        latest20 = s.tail(20)
        record = r.to_dict()
        record.update({
            "last_price_date": str(last.date.date()),
            "last_raw_close": float(last.raw_close),
            "last_raw_volume": float(last.raw_volume),
            "last_market_cap": float(last.market_cap),
            "mean_20d_dollar_volume": float(latest20.dollar_volume.mean()),
            "median_20d_dollar_volume": float(latest20.dollar_volume.median()),
            "zero_return_days_last20": int(returns.eq(0).sum()),
            "observed_return_days_last20": int(returns.notna().sum()),
            "distinct_adjusted_closes_last21": int(recent.adj_close.nunique()),
            "last_adjusted_price_change_date": str(s.loc[s.adj_close.diff().ne(0), "date"].iloc[-1].date()),
            "split_adjustment_changed_last21": bool(recent.ajexdi.nunique() > 1),
            "local_delisting_date": metadata.loc[r.security, "dldtei"] if r.security in metadata.index and pd.notna(metadata.loc[r.security, "dldtei"]) else None,
        })
        details.append(record)
    report = {"checked_at_utc": datetime.now(timezone.utc).isoformat(),
              "ranking_as_of": str(cutoff.date()), "horizon_sessions": 20,
              "status": "RESEARCH_RANKING_NOT_TRADEABLE_RECOMMENDATION",
              "freshness_probe": None, "top10": details}
    if args.reuse_probe:
        prior = json.loads((output / "current_ranking_audit.json").read_text())
        for key in ("freshness_probe", "company_metadata", "security_metadata"):
            report[key] = prior[key]
        report["freshness_checked_at_utc"] = prior.get("freshness_checked_at_utc", prior["checked_at_utc"])
    if args.probe_wrds:
        env = credential_environment(os.environ)
        with WRDSClient(wrds_username=env["WRDS_USERNAME"], use_cache=False, connect_timeout=30) as client:
            latest = client.query("""SELECT datadate, COUNT(*) AS usd_rows
                FROM comp.sec_dprc
                WHERE curcdd = 'USD' AND datadate BETWEEN %(start)s AND %(end)s
                GROUP BY datadate ORDER BY datadate DESC""",
                {"start": "2026-11-27", "end": "2026-12-01"})
            company_columns = client.columns("comp.company")
            security_columns = client.columns("comp.security")
            companies = tuple(sorted({i.split("_")[0] for i in ids}))
            cfields = [c for c in ["gvkey", "conm", "conml", "gsector", "gind", "fic"] if c in company_columns]
            sfields = [c for c in ["gvkey", "iid", "tic", "tpci", "exchg", "secstat", "dlrsni", "dldtei"] if c in security_columns]
            comp = client.query("SELECT " + ", ".join(cfields) + " FROM comp.company WHERE gvkey IN %(gvkeys)s", {"gvkeys": companies})
            sec = client.query("SELECT " + ", ".join(sfields) + " FROM comp.security WHERE gvkey IN %(gvkeys)s", {"gvkeys": companies})
            report["freshness_probe"] = json.loads(latest.to_json(orient="records", date_format="iso"))
            report["company_metadata"] = json.loads(comp.to_json(orient="records", date_format="iso"))
            report["security_metadata"] = json.loads(sec.to_json(orient="records", date_format="iso"))
            report["freshness_checked_at_utc"] = datetime.now(timezone.utc).isoformat()
    companies_by_key = {r["gvkey"]: r for r in report.get("company_metadata", [])}
    securities_by_key = {r["gvkey"] + "_" + r["iid"]: r for r in report.get("security_metadata", [])}
    external_notes = {
        "DSGR": {"note": "NASDAQ announced merger-related trading halt after November 30 after-hours, with closing expected December 1; current trade availability must be checked.",
                 "source": "https://www.nasdaqtrader.com/TraderNews.aspx?id=ECA2026-880"},
        "SLN": {"note": "Cash acquisition agreement announced October 19, 2026 at $20 per ADS; low recent volatility may reflect merger-price anchoring.",
                "source": "https://www.silence-therapeutics.com/investors/press-releases/press-releases-details/2026/Silence-Therapeutics-Enters-into-Agreement-to-be-Acquired-by-Merck-KGaA-Darmstadt-Germany/default.aspx"},
        "WHLRD": {"note": "Series D cumulative convertible preferred security, not ordinary common equity.",
                  "source": "https://www.sec.gov/Archives/edgar/data/1527541/000152754126000265/aredemptionupdateaugust520.htm"},
    }
    for r in details:
        company = companies_by_key.get(r["security"].split("_")[0], {})
        security = securities_by_key.get(r["security"], {})
        r["company_name"] = company.get("conml")
        r["security_type_code"] = security.get("tpci")
        r["metadata_exchange_code"] = security.get("exchg")
        r["metadata_security_status"] = security.get("secstat")
        r["research_filter_notes"] = []
        if r["mean_20d_dollar_volume"] < 1_000_000:
            r["research_filter_notes"].append("20-day mean dollar volume below hypothetical $1m/day research filter")
        if r["last_raw_close"] < 1:
            r["research_filter_notes"].append("Last source price below $1")
        if r["zero_return_days_last20"] >= 5:
            r["research_filter_notes"].append("At least 5/20 unchanged closes; stale/illiquid price concern")
        if r["feature_observed_fraction"] < .8:
            r["research_filter_notes"].append("More than 20% of input features missing before model imputation")
        if r["symbol"] in external_notes:
            r["corporate_action_note"] = external_notes[r["symbol"]]["note"]
            r["corporate_action_source"] = external_notes[r["symbol"]]["source"]
        r["option_quotes_verified"] = False
    report["notes"] = [
        "All prices/liquidity and ranks refer to source close November 27, 2026, not December 1 live quotes.",
        "Freshness query covers USD observations from November 27 through December 1 inclusive.",
        "Research filters are prospective examples, not thresholds fitted or validated in the historical result.",
        "Raw ranking includes all security types admitted by the original universe; preferred security WHLRD was not filtered out.",
        "Do not apply the historical top10 expansion rate to a filtered portfolio without reevaluation.",
    ]
    # Records contain no credentials; database errors are sanitized by WRDSClient.
    with (output / "current_ranking_audit.json").open("w") as f:
        json.dump(report, f, indent=2, default=str, allow_nan=False)
    pd.DataFrame(details).to_csv(output / "current_top10_enriched.csv", index=False)
    print(json.dumps({"ranking_as_of": report["ranking_as_of"], "freshness_probe": report["freshness_probe"],
                      "top10": details}, indent=2, default=str))


if __name__ == "__main__":
    main()
