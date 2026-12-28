from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from factor_pipeline.wrds_client import (
    SOURCE, WRDSClient, download_daily_bars, download_fundamentals,
    download_nasdaq_membership, download_security_metadata, iter_daily_bars,
    merge_price_processing,
)


class FakeClient:
    def __init__(self, rows, columns=None):
        self.rows = rows
        self.schemas = columns or {}
        self.calls = []

    def require_columns(self, table, required):
        return self.schemas.get(table, set(required) | {"value"})

    def query(self, sql, params=None):
        self.calls.append((sql, params))
        return self.rows.copy()


def members():
    return pd.DataFrame([{"ticker": "001234_01", "gvkey": "001234", "iid": "01", "symbol": "OLD"}])


def test_historical_nasdaq_membership_keeps_reentry_and_stable_issue_ids():
    client = FakeClient(pd.DataFrame([
        {"gvkey": "001234", "iid": "01", "symbol": "NEW", "from_date": "2020-01-01", "thru_date": "2021-05-01"},
        {"gvkey": "001234", "iid": "01", "symbol": "NEW", "from_date": "2022-01-01", "thru_date": None},
        {"gvkey": "005678", "iid": "01", "symbol": "NEW", "from_date": "2020-01-01", "thru_date": "2020-07-01"},
    ]))
    out = download_nasdaq_membership(client, "2020-01-01", "2024-01-01")
    assert len(out) == 3
    assert out["ticker"].tolist() == ["001234_01", "001234_01", "005678_01"]
    sql, params = client.calls[0]
    assert "sec_history" in sql and "h.effdate <=" in sql and "h.thrudate >=" in sql
    assert "secstat" not in sql.lower()
    assert params["exchange"] == "14"
    assert out["source"].eq(SOURCE).all()


def test_historical_exchange_coverage_is_not_fabricated_before_1998():
    with pytest.raises(ValueError, match="1998-04-01"):
        download_nasdaq_membership(FakeClient(pd.DataFrame()), "1990-01-01", "2000-01-01")


def test_metadata_needs_explicit_date_and_reason_not_departure_or_inactive_flag():
    membership = pd.concat([members(), pd.DataFrame([{"ticker": "005678_01", "gvkey": "005678", "iid": "01", "symbol": "OTHER"}])])
    membership["thru_date"] = pd.Timestamp("2024-01-01")
    client = FakeClient(pd.DataFrame([
        {"gvkey": "001234", "iid": "01", "symbol": "OLD", "dldtei": "2024-05-01", "dlrsni": "02"},
        {"gvkey": "005678", "iid": "01", "symbol": "OTHER", "dldtei": None, "dlrsni": "02"},
    ]))
    out = download_security_metadata(client, membership).set_index("ticker")
    assert out.loc["001234_01", "delisted_utc"] == pd.Timestamp("2024-05-01")
    assert pd.isna(out.loc["005678_01", "delisted_utc"])
    assert out.loc["001234_01", "delisting_source"] == "comp.security.dldtei_dlrsni"
    assert "sec_history" not in client.calls[0][0]


def test_daily_bars_adjust_prices_and_volume_but_not_market_cap():
    client = FakeClient(pd.DataFrame([
        {"gvkey": "001234", "iid": "01", "date": "2024-01-02", "prcod": 98, "prchd": 104, "prcld": 97, "prccd": 100,
         "ajexdi": 2, "cshtrd": 1000, "cshoc": 1_000_000, "qunit": 1, "curcdd": "USD", "trfd": 1.2, "adrrc": None, "tpci": "0"},
        {"gvkey": "001234", "iid": "02", "date": "2024-01-02", "prcod": 1, "prchd": 1, "prcld": 1, "prccd": 1,
         "ajexdi": 1, "cshtrd": 1, "cshoc": 1, "qunit": 1, "curcdd": "USD", "trfd": 1, "adrrc": None, "tpci": "0"},
    ]))
    out = download_daily_bars(client, members(), "2024-01-01", "2024-01-31")
    assert len(out) == 1
    row = out.iloc[0]
    assert row["open"] == 49 and row["close"] == 50 and row["raw_close"] == 100
    assert row["volume"] == 2000 and row["raw_volume"] == 1000
    assert row["market_cap"] == 100_000_000 and row["dollar_volume"] == 100_000
    assert row["total_return_close"] == 60
    assert "sec_dtrt" in client.calls[0][0]


@pytest.mark.parametrize("unit,currency,expected_raw", [
    (None, "USD", 100.), (np.nan, "USD", 100.), (100., "USD", 1.),
    (0., "USD", None), (-1., "USD", None), (np.inf, "USD", None),
    ("malformed", "USD", None), (None, "EUR", None),
])
def test_north_america_usd_unit_fallback_is_narrow_and_preserves_observed_units(unit, currency, expected_raw):
    row = {"gvkey": "001234", "iid": "01", "date": "2024-01-02", "prcod": 98, "prchd": 104, "prcld": 97, "prccd": 100,
           "ajexdi": 2, "cshtrd": 1000, "cshoc": 1_000_000, "qunit": unit, "curcdd": currency,
           "trfd": 1.2, "adrrc": None, "tpci": "0"}
    out = download_daily_bars(FakeClient(pd.DataFrame([row])), members(), "2024-01-01", "2024-01-31")
    result = out.iloc[0]
    if expected_raw is None:
        assert pd.isna(result.raw_close) and pd.isna(result.market_cap)
    else:
        assert result.raw_close == expected_raw and result.adj_close == expected_raw / 2
        assert result.market_cap == expected_raw * 1_000_000
    fallback = bool(pd.isna(unit) and currency == "USD")
    assert result.quotation_unit_native_usd_fallback == fallback
    assert out.attrs["price_processing"]["native_usd_unit_fallback_rows"] == int(fallback)
    if unit == 100:
        assert result.qunit == result.quotation_unit_used == 100
    if fallback:
        assert pd.isna(result.qunit) and result.quotation_unit_used == 1


def test_native_unit_fallback_never_fills_missing_or_nonpositive_source_prices():
    row = {"gvkey": "001234", "iid": "01", "date": "2024-01-02", "prcod": 0, "prchd": -1, "prcld": None, "prccd": None,
           "ajexdi": 2, "cshtrd": 1000, "cshoc": 1_000_000, "qunit": None, "curcdd": "USD",
           "trfd": 1.2, "adrrc": None, "tpci": "0"}
    out = download_daily_bars(FakeClient(pd.DataFrame([row])), members(), "2024-01-01", "2024-01-31")
    assert out[["raw_open", "raw_high", "raw_low", "raw_close", "adj_close", "market_cap"]].isna().all().all()
    assert out.iloc[0].quotation_unit_native_usd_fallback


def _daily_stream_fixture():
    membership = pd.DataFrame([
        {"gvkey": f"{i:06d}", "iid": "01", "symbol": f"S{i}"} for i in range(251)
    ])
    rows = []
    for i in range(251):
        for date in ("2024-01-03", "2024-01-02"):
            rows.append({
                "gvkey": f"{i:06d}", "iid": "01", "date": date,
                "prcod": 98., "prchd": 104., "prcld": 97., "prccd": 100.,
                "ajexdi": 2., "cshtrd": 1000., "cshoc": 1_000_000.,
                "qunit": [None, 1., 100., 0., "malformed"][i % 5],
                "curcdd": "USD", "trfd": 1.2,
                "adrrc": 2. if i % 2 else None, "tpci": "F" if i % 2 else "0",
            })
    rows.append(dict(rows[0], iid="02"))  # Exclude another issue of a queried company.
    return membership, pd.DataFrame(rows)


class PartitionedDailyClient(FakeClient):
    def query(self, sql, params=None):
        self.calls.append((sql, params))
        return self.rows.loc[self.rows.gvkey.isin(params["gvkeys"])].copy()


def test_daily_stream_matches_whole_history_normalization_and_audit():
    import hashlib
    from factor_pipeline.wrds_client import _members, _normalize_daily_bars

    membership, raw = _daily_stream_fixture()
    # Normalize one combined history as the pre-streaming collector did. Company
    # boundaries must not change any value, dtype, ordering or aggregate audit.
    expected = _normalize_daily_bars(raw, _members(membership))
    client = PartitionedDailyClient(raw)
    actual = download_daily_bars(client, membership, "2024-01-01", "2024-01-31")
    pd.testing.assert_frame_equal(actual, expected, check_exact=True)
    assert actual.attrs == expected.attrs
    assert [len(params["gvkeys"]) for _, params in client.calls] == [250, 1]
    for sql, params in client.calls:
        # Query whitespace is part of the persisted cache identity. Pin the
        # pre-streaming query so a refactor cannot discard completed downloads.
        assert hashlib.sha256(sql.encode()).hexdigest() == "09161d951a907c4ab7562611e5725afae58de37eb1bac356c69cfc789606d00f"
        assert params["start"] == "2024-01-01" and params["end"] == "2024-01-31"
    counts = actual.attrs["price_processing"]
    assert counts["source_rows"] == 502
    assert counts["native_usd_unit_fallback_rows"] == 102
    assert counts["observed_valid_quotation_unit_rows"] == 200
    assert counts["explicit_invalid_quotation_unit_rows"] == 200


def test_daily_stream_queries_lazily_and_releases_previous_batches():
    import weakref

    membership, raw = _daily_stream_fixture()
    raw_refs, normalized_refs = [], []

    class ReleasingClient(PartitionedDailyClient):
        def query(self, sql, params=None):
            assert all(ref() is None for ref in raw_refs + normalized_refs)
            batch = super().query(sql, params)
            raw_refs.append(weakref.ref(batch))
            return batch

    client = ReleasingClient(raw)
    stream = iter_daily_bars(client, membership, "2024-01-01", "2024-01-31")
    assert client.calls == []
    first = next(stream)
    assert len(client.calls) == 1 and len(first) == 500
    assert raw_refs[0]() is None
    normalized_refs.append(weakref.ref(first))
    del first
    second = next(stream)
    assert len(client.calls) == 2 and len(second) == 2
    assert all(ref() is None for ref in raw_refs + normalized_refs)
    with pytest.raises(StopIteration):
        next(stream)


def test_daily_stream_rejects_duplicates_and_cross_partition_rows():
    membership, raw = _daily_stream_fixture()
    duplicated = pd.concat([raw, raw.iloc[[0]]], ignore_index=True)
    with pytest.raises(RuntimeError, match="duplicate issue/date"):
        next(iter_daily_bars(PartitionedDailyClient(duplicated), membership, "2024-01-01", "2024-01-31"))
    # A broken query/cache client must not allow the same company to be emitted
    # from two partitions, bypassing per-batch duplicate validation.
    with pytest.raises(RuntimeError, match="outside its requested batch"):
        next(iter_daily_bars(FakeClient(raw), membership, "2024-01-01", "2024-01-31"))


def test_daily_stream_empty_membership_and_missing_source_rows():
    client = FakeClient(pd.DataFrame())
    assert list(iter_daily_bars(client, pd.DataFrame(), "2024-01-01", "2024-01-31")) == []
    assert client.calls == []
    with pytest.raises(RuntimeError, match="No USD daily bars"):
        list(iter_daily_bars(client, members(), "2024-01-01", "2024-01-31"))


def test_price_processing_merge_preserves_policies_and_rejects_conflicts():
    first = {"source_rows": 3, "quotation_unit_policy": "unchanged"}
    second = {"source_rows": 5, "quotation_unit_policy": "unchanged"}
    assert merge_price_processing(iter([first, second])) == dict(first, source_rows=8)
    assert first["source_rows"] == 3
    assert merge_price_processing([]) == {}
    with pytest.raises(ValueError, match="policies"):
        merge_price_processing([first, dict(second, quotation_unit_policy="different")])


def financial_row(quarter, date, rdq, oancfy, capxy, year=2024):
    row = dict(gvkey="001234", datadate=date, rdq=rdq, fyearq=year, fqtr=quarter,
               atq=100, actq=50, ltq=40, lctq=10, seqq=60, ceqq=55, dlttq=15, dlcq=5,
               cheq=3, saleq=20, revtq=21, cogsq=10, oiadpq=8, niq=6,
               epspxq=0.6, epsfxq=0.5, cshprq=10, cshfdq=12,
               oancfy=oancfy, capxy=capxy)
    return row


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
    assert out["shares_basic"].eq(10e6).all()
    assert out["assets"].eq(100e6).all()
    assert out["basic_eps"].eq(0.6).all()
    assert out["filing_date"].isna().all()
    assert out.attrs["source"] == SOURCE


def test_fundamentals_missing_quarter_is_not_treated_as_a_quarter_of_cash_flow():
    client = FakeClient(pd.DataFrame([
        financial_row(1, "2024-03-31", "2024-04-25", 8, 2),
        financial_row(3, "2024-09-30", "2024-10-25", 30, 9),
    ]))
    out = download_fundamentals(client, members(), "2024-01-01", "2024-12-31")
    assert np.isnan(out.iloc[1]["operating_cash_flow"])
    assert np.isnan(out.iloc[1]["capex"])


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


def test_ambiguous_fundamental_periods_fail_by_default_and_emit_audit():
    rows = [financial_row(1, "2024-03-31", "2024-04-25", 8, 2),
            financial_row(2, "2024-03-31", "2024-04-25", 12, 3)]
    audits = []
    with pytest.raises(RuntimeError, match="ambiguous duplicate"):
        download_fundamentals(FakeClient(pd.DataFrame(rows)), members(), "2024-01-01", "2024-12-31",
                              ambiguity_audit=audits.append)
    assert len(audits) == 1 and len(audits[0]) == 2
    assert audits[0].source.eq(SOURCE).all()
    assert audits[0].ambiguity_policy.eq("error").all()


def test_drop_ambiguous_period_omits_every_variant_and_preserves_other_reports():
    rows = [financial_row(1, "2024-03-31", "2024-04-25", 8, 2),
            financial_row(2, "2024-06-30", "2024-07-25", 19, 5),
            financial_row(1, "2024-06-30", "2024-07-25", 10, 3),
            financial_row(3, "2024-09-30", "2024-10-25", 30, 9)]
    audits = []
    client = FakeClient(pd.DataFrame(rows))
    out = download_fundamentals(client, members(), "2024-01-01", "2024-12-31",
                               duplicate_policy="drop", ambiguity_audit=audits.append)
    assert out.end_date.tolist() == list(pd.to_datetime(["2024-03-31", "2024-09-30"]))
    assert out.ticker.eq("001234_01").all()  # The company is retained.
    assert np.isnan(out.iloc[1].operating_cash_flow)  # Never bridge missing Q2 YTD.
    assert audits[0].fqtr.tolist() == [2, 1]
    stats = out.attrs["ambiguity_audit"]
    assert stats["ambiguous_periods"] == stats["affected_companies"] == 1
    assert stats["omitted_rows"] == 2 and stats["exact_duplicate_excess_rows"] == 0
    assert stats["omitted_companies_from_price_universe"] == 0
    default_client = FakeClient(pd.DataFrame(rows[:1]))
    download_fundamentals(default_client, members(), "2024-01-01", "2024-12-31")
    assert client.calls == default_client.calls  # Policy never changes SQL/cache identity.


def test_duplicate_validation_ignores_invalid_quarters_and_future_releases():
    rows = [financial_row(1, "2024-03-31", "2024-04-25", 8, 2),
            financial_row(None, "2024-03-31", "2024-04-25", 12, 3),
            financial_row(2, "2024-06-30", "2024-07-25", 19, 5),
            financial_row(1, "2024-06-30", "2025-01-01", 10, 3)]
    out = download_fundamentals(FakeClient(pd.DataFrame(rows)), members(), "2024-01-01", "2024-12-31")
    assert len(out) == 2
    assert out.operating_cash_flow.tolist() == [8e6, 11e6]
    assert out.attrs["ambiguity_audit"]["ambiguous_rows"] == 0


def test_drop_policy_counts_exact_duplicates_without_arbitrary_representative():
    row = financial_row(1, "2024-03-31", "2024-04-25", 8, 2)
    rows = [row, row, financial_row(2, "2024-06-30", "2024-07-25", 19, 5)]
    out = download_fundamentals(FakeClient(pd.DataFrame(rows)), members(), "2024-01-01", "2024-12-31", duplicate_policy="drop")
    assert len(out) == 1 and out.iloc[0].fiscal_period == "Q2"
    assert out.attrs["ambiguity_audit"]["exact_duplicate_excess_rows"] == 1
    assert out.attrs["ambiguity_audit"]["omitted_rows"] == 2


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
    assert len(list((tmp_path / "compustat_wrds_v1").rglob("*.parquet"))) == 2


def test_query_failure_is_actionable_and_does_not_expose_credentials():
    def raw_sql(*args, **kwargs):
        raise ValueError("postgres://user:secret@host/table")
    client = WRDSClient(connection=SimpleNamespace(raw_sql=raw_sql))
    with pytest.raises(RuntimeError, match="subscription/table access") as exc:
        client.query("select * from comp.sec_dprc")
    assert "secret" not in str(exc.value)


def test_missing_required_schema_fails_clearly():
    client = WRDSClient(connection=SimpleNamespace(raw_sql=lambda *a, **kw: pd.DataFrame({"column_name": ["gvkey"]})))
    with pytest.raises(RuntimeError, match="missing required columns: iid"):
        client.require_columns("comp.security", {"gvkey", "iid"})


def test_missing_username_fails_without_prompting(monkeypatch):
    monkeypatch.delenv("WRDS_USERNAME", raising=False)
    with pytest.raises(RuntimeError, match="WRDS_USERNAME is required"):
        WRDSClient().query("select 1")


def test_adr_market_cap_uses_receipt_ratio_and_missing_ratio_stays_unknown():
    base = {"gvkey": "001234", "iid": "01", "date": "2024-01-02", "prcod": 98, "prchd": 104, "prcld": 97, "prccd": 100,
            "ajexdi": 2, "cshtrd": 1000, "cshoc": 1_000_000, "qunit": 1, "curcdd": "USD", "trfd": 1.2, "adrrc": 2, "tpci": "F"}
    client = FakeClient(pd.DataFrame([base, dict(base, date="2024-01-03", adrrc=None)]))
    out = download_daily_bars(client, members(), "2024-01-01", "2024-01-31")
    assert out.iloc[0]["market_cap"] == 50_000_000
    assert pd.isna(out.iloc[1]["market_cap"])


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
