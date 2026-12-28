from __future__ import annotations

from types import SimpleNamespace
import warnings

import numpy as np
import pandas as pd
import pytest

from factor_pipeline.wrds_client import (
    SOURCE, WRDSClient, download_daily_bars, download_fundamentals,
    download_nasdaq_membership, download_security_metadata,
)


def ccm_link(permno=10001, gvkey="001234", start=None, end=None):
    return {"permno": permno, "gvkey": gvkey, "link_start_date": start, "link_end_date": end}


class FakeClient:
    fundamentals_link_method = "ccm"

    def __init__(self, rows, columns=None, links=None):
        self.rows = rows
        self.schemas = columns or {}
        self.links = pd.DataFrame([ccm_link()]) if links is None else links
        self.calls = []

    def require_columns(self, table, required):
        return self.schemas.get(table, set(required))

    def query(self, sql, params=None):
        self.calls.append((sql, params))
        return (self.links if "ccmxpf_lnkhist" in sql else self.rows).copy()


def members():
    return pd.DataFrame([{"ticker": "10001", "permno": 10001, "symbol": "OLD"}])


class HistoricalClient(FakeClient):
    fundamentals_link_method = "historical_cusip"

    def query(self, sql, params=None):
        self.calls.append((sql, params))
        if "crsp.stksecurityinfohist" in sql:
            return pd.DataFrame([{"permno": 10001, "cusip": "12345610", "from_date": "2020-01-01", "thru_date": None}])
        if "comp.sec_idhist" in sql:
            return pd.DataFrame([{"gvkey": "001234", "iid": "02", "cusip": "123456109", "from_date": "2020-01-01", "thru_date": "2900-01-01"}])
        if "comp.sec_history" in sql:
            return pd.DataFrame([{"gvkey": "001234", "iid": "01", "primary_iid": "01", "from_date": "1900-01-01", "thru_date": None}])
        if "comp.fundq" in sql:
            return self.rows.copy()
        raise AssertionError("Unexpected table query")


def test_historical_nasdaq_membership_keeps_reentry_and_stable_permnos():
    client = FakeClient(pd.DataFrame([
        {"permno": 10001.0, "symbol": "OLD", "from_date": "1990-01-01", "thru_date": "2021-05-01"},
        {"permno": 10001, "symbol": "NEW", "from_date": "2022-01-01", "thru_date": None},
        {"permno": 10002, "symbol": "NEW", "from_date": "2020-01-01", "thru_date": "2020-07-01"},
    ]))
    out = download_nasdaq_membership(client, "1990-01-01", "2024-01-01")
    assert out["ticker"].tolist() == ["10001", "10001", "10002"]
    assert out["symbol"].tolist() == ["OLD", "NEW", "NEW"]
    sql, params = client.calls[0]
    assert "crsp.stksecurityinfohist" in sql and "h.secinfostartdt <=" in sql and "h.secinfoenddt >=" in sql
    assert "securityactiveflg" not in sql.lower() and "stocknames" not in sql.lower()
    assert params["exchange"] == "Q"
    assert out["source"].eq("crsp_wrds").all()


@pytest.mark.parametrize("permno", [None, "wrong", 10001.5, -1, np.inf])
def test_malformed_security_ids_fail_instead_of_colliding(permno):
    raw = pd.DataFrame([{"permno": permno, "symbol": "X", "from_date": "2020-01-01", "thru_date": None}])
    with pytest.raises(RuntimeError, match="PERMNO"):
        download_nasdaq_membership(FakeClient(raw), "2020-01-01", "2024-01-01")


def test_metadata_keeps_actual_last_trade_and_exclusive_recovery_boundary():
    membership = pd.concat([members(), pd.DataFrame([{"ticker": "10002", "permno": 10002, "symbol": "OTHER"}])])
    membership["thru_date"] = pd.Timestamp("2024-01-01")
    client = FakeClient(pd.DataFrame([
        {"permno": 10001, "delistingdt": "2024-05-03", "delactiontype": "GDR", "delstatustype": "V", "delreasontype": "BKPY", "delret": -0.9},
    ]))
    out = download_security_metadata(client, membership).set_index("ticker")
    assert out.loc["10001", "delistingdt"] == pd.Timestamp("2024-05-03")
    assert out.loc["10001", "delisted_utc"] == pd.Timestamp("2024-05-04")
    assert out.loc["10001", "delret"] == -0.9
    assert pd.isna(out.loc["10002", "delisted_utc"])
    assert out.loc["10001", "delisting_source"] == "crsp.stkdelists.delistingdt_plus_one_day"
    assert "sec_history" not in client.calls[0][0]


def test_metadata_with_no_delisting_events_preserves_all_members():
    out = download_security_metadata(FakeClient(pd.DataFrame()), members())
    assert out["ticker"].tolist() == ["10001"]
    assert out["delisted_utc"].isna().all()


def daily_row(**changes):
    row = {"permno": 10001, "date": "2024-01-02", "dlyopen": 98, "dlyhigh": 104,
           "dlylow": 97, "dlyprc": 100, "dlyvol": 1000, "dlycap": 100_001,
           "dlyshrout": 1000, "dlycumfacpr": 2, "dlycumfacshr": 3,
           "dlyret": 0.01, "dlydelflg": "N"}
    return row | changes


def test_daily_bars_use_separate_price_and_share_factors_and_documented_units():
    client = FakeClient(pd.DataFrame([daily_row(), daily_row(permno=10002)]))
    out = download_daily_bars(client, members(), "2024-01-01", "2024-01-31")
    assert len(out) == 1
    row = out.iloc[0]
    assert row["open"] == 49 and row["close"] == 50 and row["raw_close"] == 100
    assert row["volume"] == 3000 and row["raw_volume"] == 1000
    assert row["shares_outstanding"] == 1_000_000
    assert row["market_cap"] == 100_001_000 and row["dollar_volume"] == 100_000
    assert row["total_return_close"] == 50 and row["crsp_return"] == 0.01
    sql, params = client.calls[0]
    assert "crsp.stkdlysecuritydata" in sql and "crsp.stkdlycumulativeadjfactor" in sql
    assert "p.dlydelflg = 'N'" in sql and params["permnos"] == (10001,)


def test_ciz_terminal_return_rows_are_not_double_counted_with_separate_terminal_value():
    client = FakeClient(pd.DataFrame([
        daily_row(date="2024-01-02", dlyprc=100),
        daily_row(date="2024-01-03", dlyprc=80, dlyret=-0.2),
        daily_row(date="2024-01-04", dlyprc=8, dlyret=-0.9, dlydelflg="Y"),
    ]))
    out = download_daily_bars(client, members(), "2024-01-01", "2024-01-31")
    assert len(out) == 2 and out.iloc[-1]["raw_close"] == 80
    assert out.iloc[-1]["total_return_close"] == 40


def test_crsp_delisting_settles_from_final_trade_using_actual_delret():
    from factor_pipeline.panel import compute_forward_returns

    raw = pd.DataFrame([
        daily_row(date="2024-05-02", dlyprc=100, dlycumfacpr=1),
        daily_row(date="2024-05-03", dlyprc=80, dlycumfacpr=1),
        daily_row(date="2024-05-06", dlyprc=8, dlycumfacpr=1, dlydelflg="Y"),
    ])
    bars = download_daily_bars(FakeClient(raw), members(), "2024-05-01", "2024-05-07")
    events = pd.DataFrame([{
        "permno": 10001, "delistingdt": "2024-05-03", "delactiontype": "GDR",
        "delstatustype": "V", "delreasontype": "BKPY", "delret": -0.9,
    }])
    metadata = download_security_metadata(FakeClient(events), members())
    dates = pd.to_datetime(["2024-05-02", "2024-05-03", "2024-05-06"])
    close = bars.pivot(index="date", columns="ticker", values="close").reindex(dates)
    returns = compute_forward_returns(close, ticker_metadata=metadata)
    assert returns.iloc[0, 0] == pytest.approx(-0.2)
    assert returns.iloc[1, 0] == pytest.approx(-0.9)
    assert pd.isna(returns.iloc[2, 0])


def test_missing_adjustments_remain_unknown_not_unadjusted():
    client = FakeClient(pd.DataFrame([daily_row(dlycumfacpr=None, dlycumfacshr=0)]))
    row = download_daily_bars(client, members(), "2024-01-01", "2024-01-31").iloc[0]
    assert pd.isna(row["close"]) and pd.isna(row["volume"])
    assert row["raw_close"] == 100 and row["market_cap"] == 100_001_000


def test_nullable_wrds_numbers_match_float64_values_without_assignment_warning():
    raw = pd.DataFrame([
        daily_row(date="2024-01-02", dlyret=np.nan),
        daily_row(date="2024-01-03", dlyret=0.2),
        daily_row(date="2024-01-04", dlyret=np.nan),
        daily_row(date="2024-01-05", dlyret=0.1),
        daily_row(date="2024-01-08", dlycumfacpr=np.nan, dlyvol=np.nan),
    ])
    numeric = [column for column in raw if column.startswith("dly") and column != "dlydelflg"]
    expected = download_daily_bars(FakeClient(raw), members(), "2024-01-01", "2024-01-31")
    nullable = raw.astype({column: "Float64" for column in numeric})
    assert nullable.loc[2, "dlyret"] is pd.NA
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        actual = download_daily_bars(FakeClient(nullable), members(), "2024-01-01", "2024-01-31")
    pd.testing.assert_frame_equal(actual, expected)
    assert actual["total_return_close"].dtype == np.dtype("float64")
    assert actual["total_return_close"].iloc[:2].tolist() == [50.0, 60.0]
    assert actual["total_return_close"].iloc[2:].isna().all()


def financial_row(quarter, date, rdq, oancfy, capxy, year=2024, gvkey="001234"):
    return dict(gvkey=gvkey, datadate=date, rdq=rdq, fyearq=year, fqtr=quarter, fyr=12,
                atq=100, actq=50, ltq=40, lctq=10, seqq=60, ceqq=55, dlttq=15, dlcq=5,
                cheq=3, saleq=20, revtq=21, cogsq=10, oiadpq=8, niq=6,
                epspxq=0.6, epsfxq=0.5, cshprq=10, cshfdq=12,
                oancfy=oancfy, capxy=capxy)


def test_fundamentals_scale_millions_and_difference_ytd_at_actual_availability():
    client = FakeClient(pd.DataFrame([
        financial_row(1, "2024-03-31", "2024-04-25", 8, 2),
        financial_row(2, "2024-06-30", "2024-07-25", 19, 5),
        financial_row(3, "2024-09-30", None, 30, 9),
    ]))
    out = download_fundamentals(client, members(), "2024-01-01", "2024-12-31")
    assert out["available_date"].tolist() == list(pd.to_datetime(["2024-04-26", "2024-07-26", "2024-11-29"]))
    assert out["operating_cash_flow"].tolist() == [8e6, 11e6, 11e6]
    assert out["capex"].tolist() == [2e6, 3e6, 4e6]
    assert out["shares_basic"].eq(10e6).all() and out["assets"].eq(100e6).all()
    assert out["basic_eps"].eq(0.6).all() and out["filing_date"].isna().all()
    assert out["ticker"].eq("10001").all() and out["gvkey"].eq("001234").all()
    assert out.attrs["source"] == SOURCE
    sql, params = client.calls[0]
    assert "linktype IN ('LC', 'LU')" in sql and "linkprim IN ('P', 'C')" in sql
    assert params["permnos"] == (10001,)
    assert client.calls[1][1]["gvkeys"] == ("001234",)


def test_fundamentals_missing_quarter_is_not_treated_as_a_quarter_of_cash_flow():
    client = FakeClient(pd.DataFrame([
        financial_row(1, "2024-03-31", "2024-04-25", 8, 2),
        financial_row(3, "2024-09-30", "2024-10-25", 30, 9),
    ]))
    out = download_fundamentals(client, members(), "2024-01-01", "2024-12-31")
    assert np.isnan(out.iloc[1]["operating_cash_flow"]) and np.isnan(out.iloc[1]["capex"])


def test_fundamentals_do_not_use_unreleased_previous_quarter_or_future_reports():
    client = FakeClient(pd.DataFrame([
        financial_row(1, "2024-03-31", "2024-12-01", 8, 2),
        financial_row(2, "2024-06-30", "2024-07-25", 19, 5),
        financial_row(3, "2024-09-30", "2025-01-01", 30, 9),
    ]))
    out = download_fundamentals(client, members(), "2024-01-01", "2024-12-31")
    assert len(out) == 2
    assert out.iloc[0]["end_date"] == pd.Timestamp("2024-06-30")
    assert np.isnan(out.iloc[0]["operating_cash_flow"])


def test_ccm_link_dates_seed_public_reports_and_exclude_expired_company_reports():
    links = pd.DataFrame([
        ccm_link(start="2024-05-01", end="2024-06-30"),
        ccm_link(gvkey="005678", start="2024-07-01"),
    ])
    client = FakeClient(pd.DataFrame([
        financial_row(1, "2024-03-31", "2024-04-25", 8, 2),
        financial_row(2, "2024-06-30", "2024-07-25", 19, 5),
        financial_row(1, "2024-03-31", "2024-04-25", 10, 3, gvkey="005678"),
        financial_row(2, "2024-06-30", "2024-07-25", 21, 7, gvkey="005678"),
    ]), links=links)
    out = download_fundamentals(client, members(), "2024-01-01", "2024-12-31")
    assert out["available_date"].tolist() == list(pd.to_datetime(["2024-05-01", "2024-07-01", "2024-07-26"]))
    assert out["gvkey"].tolist() == ["001234", "005678", "005678"]
    assert out.iloc[0]["link_end_date"] == pd.Timestamp("2024-06-30")
    assert out.iloc[-1]["operating_cash_flow"] == 11e6


def test_ccm_merges_adjacent_same_company_links_but_rejects_ambiguous_companies():
    raw = pd.DataFrame([financial_row(1, "2024-03-31", "2024-04-25", 8, 2)])
    links = pd.DataFrame([ccm_link(end="2024-05-01"), ccm_link(start="2024-05-02")])
    out = download_fundamentals(FakeClient(raw, links=links), members(), "2024-01-01", "2024-12-31")
    assert len(out) == 1 and out["link_start_date"].isna().all() and out["link_end_date"].isna().all()
    links.loc[1, "gvkey"] = "005678"
    links.loc[1, "link_start_date"] = "2024-05-01"
    with pytest.raises(RuntimeError, match="overlapping links"):
        download_fundamentals(FakeClient(raw, links=links), members(), "2024-01-01", "2024-12-31")


def test_no_ccm_link_does_not_fabricate_fundamentals_by_ticker_symbol():
    client = FakeClient(pd.DataFrame([financial_row(1, "2024-03-31", "2024-04-25", 8, 2)]), links=pd.DataFrame())
    assert download_fundamentals(client, members(), "2024-01-01", "2024-12-31").empty
    assert len(client.calls) == 1


def test_cache_is_provider_namespaced_and_query_params_sensitive(tmp_path):
    calls = []
    def raw_sql(sql, params):
        calls.append((sql, params))
        return pd.DataFrame({"x": [params["x"]]})
    client = WRDSClient(cache_dir=tmp_path, connection=SimpleNamespace(raw_sql=raw_sql))
    assert client.query("select %(x)s", {"x": 1}).iloc[0, 0] == 1
    assert client.query("select %(x)s", {"x": 1}).iloc[0, 0] == 1
    assert client.query("select %(x)s", {"x": 2}).iloc[0, 0] == 2
    assert len(calls) == 2
    assert len(list((tmp_path / "crsp_wrds_v1").rglob("*.parquet"))) == 2


def test_refresh_bypasses_and_replaces_old_query_cache(tmp_path):
    values = iter([1, 2])
    connection = SimpleNamespace(raw_sql=lambda *a, **kw: pd.DataFrame({"x": [next(values)]}))
    client = WRDSClient(cache_dir=tmp_path, connection=connection)
    assert client.query("select x").iloc[0, 0] == 1
    assert WRDSClient(cache_dir=tmp_path, connection=connection, refresh_cache=True).query("select x").iloc[0, 0] == 2
    assert client.query("select x").iloc[0, 0] == 2


def test_query_failure_is_actionable_and_does_not_expose_credentials():
    def raw_sql(*args, **kwargs):
        raise ValueError("postgres://user:secret@host/table")
    client = WRDSClient(connection=SimpleNamespace(raw_sql=raw_sql))
    with pytest.raises(RuntimeError, match="subscription/table access") as exc:
        client.query("select * from crsp.stkdlysecuritydata")
    assert "secret" not in str(exc.value)


def test_missing_required_schema_fails_clearly():
    client = WRDSClient(connection=SimpleNamespace(raw_sql=lambda *a, **kw: pd.DataFrame({"column_name": ["permno"]})))
    with pytest.raises(RuntimeError, match="missing required columns: dlyprc"):
        client.require_columns("crsp.stkdlysecuritydata", {"permno", "dlyprc"})


def test_missing_username_fails_without_prompting(monkeypatch):
    monkeypatch.delenv("WRDS_USERNAME", raising=False)
    with pytest.raises(RuntimeError, match="WRDS_USERNAME is required"):
        WRDSClient().query("select 1")


def mock_wrds_connection(monkeypatch, error=None):
    """Exercise WRDS bootstrap/SQLAlchemy setup entirely in memory."""
    import importlib
    import sqlalchemy

    captured = {"disposed": 0, "connection_closed": 0}
    connection = SimpleNamespace(close=lambda: captured.__setitem__("connection_closed", captured["connection_closed"] + 1))

    def connect():
        if error is not None:
            raise error
        return connection

    engine = SimpleNamespace(connect=connect, dispose=lambda: captured.__setitem__("disposed", captured["disposed"] + 1))

    def make_engine(url, **kwargs):
        captured.update(url=url, engine_kwargs=kwargs)
        return engine

    def wrds_factory(**kwargs):
        captured["wrds_kwargs"] = kwargs
        return SimpleNamespace(close=lambda: (connection.close(), engine.dispose()))

    real_import = importlib.import_module
    monkeypatch.setattr(importlib, "import_module", lambda name, *a, **kw: SimpleNamespace(Connection=wrds_factory)
                        if name == "wrds" else real_import(name, *a, **kw))
    monkeypatch.setattr(sqlalchemy, "create_engine", make_engine)
    return captured


@pytest.mark.parametrize("timeout", [0, -1, True, 1.5, "60", None])
def test_connect_timeout_rejects_invalid_values(timeout):
    with pytest.raises(ValueError, match="at least 1 second"):
        WRDSClient(connect_timeout=timeout)


@pytest.mark.parametrize("timeout", [60, 120])
def test_connection_uses_noninteractive_libpq_and_allows_duo_wait(monkeypatch, timeout):
    captured = mock_wrds_connection(monkeypatch)
    kwargs = {} if timeout == 60 else {"connect_timeout": timeout}
    client = WRDSClient(wrds_username="mock_user", **kwargs)
    client._connect()
    assert captured["wrds_kwargs"] == {"autoconnect": False, "wrds_username": "mock_user"}
    assert captured["url"].password is None
    assert captured["engine_kwargs"]["connect_args"] == {"sslmode": "require", "connect_timeout": timeout}
    client.close()
    assert captured["connection_closed"] == 1
    assert captured["disposed"] == 1


@pytest.mark.parametrize("diagnostic, category, useful_text", [
    ("fe_sendauth: no password supplied", "missing_password", ".pgpass/PGPASSFILE"),
    ("FATAL: PAM authentication failed for user mock_user", "authentication_failed", "credentials, Duo approval, or account restrictions"),
    ("FATAL: password authentication failed for user mock_user", "authentication_failed", "rejected password"),
    ("connection timeout expired", "timeout", "Duo Mobile push"),
    ("could not translate host name example", "dns", "DNS"),
    ("connection to server failed: Connection refused", "network", "9737"),
    ("SSL error: certificate verify failed", "configuration", "SSL"),
])
def test_connect_errors_are_specific_private_and_dispose_engine(monkeypatch, diagnostic, category, useful_text):
    from sqlalchemy.exc import OperationalError

    private_text = "postgresql://private_user:password-secret@example/private_database"
    error = OperationalError("select secret_statement", {}, RuntimeError(f"{diagnostic}; {private_text}"))
    captured = mock_wrds_connection(monkeypatch, error)
    client = WRDSClient(wrds_username="mock_user")
    with pytest.raises(RuntimeError, match=rf"\[{category}\]") as raised:
        client._connect()
    rendered = str(raised.value)
    assert useful_text in rendered
    for secret in ["private_user", "password-secret", "private_database", "secret_statement", "mock_user"]:
        assert secret not in rendered
    assert captured["disposed"] == 1
    assert client._connection is None
    assert raised.value.__cause__ is None
    assert raised.value.__suppress_context__


def test_connect_uses_wrapped_sqlstate_without_echoing_diagnostic(monkeypatch):
    from sqlalchemy.exc import OperationalError

    original = RuntimeError("opaque diagnostic containing private_password")
    original.pgcode = "28P01"
    captured = mock_wrds_connection(monkeypatch, OperationalError(None, None, original))
    with pytest.raises(RuntimeError, match="rejected password") as raised:
        WRDSClient(wrds_username="mock_user")._connect()
    assert "private_password" not in str(raised.value)
    assert captured["disposed"] == 1


@pytest.mark.parametrize("original, category", [
    (ModuleNotFoundError("secret_module_name"), "dependency"),
    (TypeError("private configuration detail"), "configuration"),
    (RuntimeError("private unknown failure"), "connection_failed"),
])
def test_unclassified_setup_failure_never_echoes_raw_error(monkeypatch, original, category):
    captured = mock_wrds_connection(monkeypatch, original)
    with pytest.raises(RuntimeError, match=rf"\[{category}\]") as raised:
        WRDSClient(wrds_username="mock_user")._connect()
    assert str(original) not in str(raised.value)
    assert captured["disposed"] == 1


def test_historical_links_download_full_statements_without_ccm_or_primary_filter():
    client = HistoricalClient(pd.DataFrame([financial_row(1, "2024-03-31", "2024-04-25", 8, 2)]))
    out = download_fundamentals(client, members(), "2024-01-01", "2024-12-31")
    assert out["ticker"].tolist() == ["10001"]
    assert out["gvkey"].tolist() == ["001234"]
    assert out.iloc[0]["available_date"] == pd.Timestamp("2024-04-26")
    assert out.iloc[0]["operating_cash_flow"] == 8_000_000
    assert out.attrs["fundamentals_link_method"] == "historical_cusip"
    assert "match_method" not in out and "iid" not in out
    assert client.link_audit["summary"]["n_securities_with_financials"] == 1
    assert set(client.link_audit) >= {"links", "candidates", "crsp_history", "compustat_history", "primary_history", "summary"}
    queries = "\n".join(sql for sql, _ in client.calls)
    assert "ccmxpf_lnkhist" not in queries and "hdrcusip" not in queries
    assert "item = 'CUSIP'" in queries and "efffrom <=" in queries
    assert "item = 'PRIHISTUSA'" in queries


def test_unknown_link_method_rejected_before_connecting():
    with pytest.raises(ValueError, match="fundamentals_link_method"):
        WRDSClient(fundamentals_link_method="guess_ticker")


def test_fundq_competing_fiscal_calendars_create_a_dated_missing_barrier():
    rows = [financial_row(1, "2024-03-31", "2024-04-25", 8, 2),
            financial_row(2, "2024-06-30", "2024-07-25", 19, 5),
            financial_row(3, "2024-06-30", "2024-08-01", 99, 8),
            financial_row(2, "2024-09-30", "2024-10-25", 30, 9)]
    rows[2]["fyr"] = 9
    client = FakeClient(pd.DataFrame(rows))
    out = download_fundamentals(client, members(), "2024-01-01", "2024-12-31")
    assert len(out) == 3
    marker = out.loc[out["fundq_ambiguous"]].iloc[0]
    assert marker["available_date"] == pd.Timestamp("2024-07-26")
    assert pd.isna(marker["assets"]) and pd.isna(marker["operating_cash_flow"])
    # The later apparent Q2 cannot difference back across the missing period.
    assert pd.isna(out.iloc[-1]["operating_cash_flow"])
    assert len(client.link_audit["fundq_quality"]) == 2
    assert client.link_audit["summary"]["n_ambiguous_financial_quarters"] == 1


def test_ytd_differences_never_cross_a_fiscal_year_end_month_change():
    rows = [financial_row(1, "2024-03-31", "2024-04-25", 8, 2),
            financial_row(2, "2024-06-30", "2024-07-25", 19, 5)]
    rows[1]["fyr"] = 6
    out = download_fundamentals(FakeClient(pd.DataFrame(rows)), members(), "2024-01-01", "2024-12-31")
    assert out.iloc[0]["operating_cash_flow"] == 8_000_000
    assert pd.isna(out.iloc[1]["operating_cash_flow"])
