import numpy as np
import pandas as pd

from factor_pipeline.fundamental_factors import flatten_financials, build_ttm_financials, fundamentals_to_daily, build_fundamental_factors


def test_daily_alignment_preserves_fieldwise_missing_and_duplicate_release_policy():
    dates = pd.to_datetime(["2020-01-02", "2020-01-03", "2020-01-06", "2020-01-07"])
    flat = pd.DataFrame({
        "ticker": ["B", "A", "A", "A", "A"],
        "available_date": pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-04", "2020-01-04", "2020-01-07"]),
        "revenues": [10., 1., 2., 3., np.nan],
        "assets": [np.nan, 5., 6., np.nan, 9.],
    })
    daily = fundamentals_to_daily(flat, dates, ["A", "MISSING", "B"])
    # Weekend releases first appear Monday. Last nonmissing duplicate wins
    # separately by field, and a later missing report retains the older value.
    expected_revenues = pd.DataFrame({"A": [1., 1., 3., 3.], "MISSING": np.nan, "B": 10.}, index=dates)
    expected_assets = pd.DataFrame({"A": [5., 5., 6., 9.], "MISSING": np.nan, "B": np.nan}, index=dates)
    pd.testing.assert_frame_equal(daily["revenues"], expected_revenues)
    pd.testing.assert_frame_equal(daily["assets"], expected_assets)


def sample_record(filing_date="2024-05-10"):
    return {
        "ticker": "AAPL",
        "tickers": ["AAPL"],
        "start_date": "2024-01-01",
        "end_date": "2024-03-31",
        "filing_date": filing_date,
        "timeframe": "ttm",
        "financials": {
            "income_statement": {
                "revenues": {"value": 1000},
                "gross_profit": {"value": 400},
                "operating_income_loss": {"value": 250},
                "net_income_loss": {"value": 200},
                "diluted_average_shares": {"value": 100},
            },
            "balance_sheet": {
                "assets": {"value": 2000},
                "equity": {"value": 1000},
                "long_term_debt": {"value": 300},
                "cash_and_cash_equivalents": {"value": 50},
                "current_assets": {"value": 600},
                "current_liabilities": {"value": 300},
            },
            "cash_flow_statement": {
                "net_cash_flow_from_operating_activities": {"value": 220},
                "capital_expenditure": {"value": -20},
            },
        },
    }


def quarterly_record(end_date, filing_date, revenues, net_income, assets):
    return {
        "ticker": "AAPL",
        "tickers": ["AAPL"],
        "start_date": str(pd.Timestamp(end_date) - pd.offsets.QuarterEnd(startingMonth=12) + pd.Timedelta(days=1)),
        "end_date": end_date,
        "filing_date": filing_date,
        "timeframe": "quarterly",
        "financials": {
            "income_statement": {
                "revenues": {"value": revenues},
                "net_income_loss": {"value": net_income},
                "diluted_average_shares": {"value": 100},
            },
            "balance_sheet": {
                "assets": {"value": assets},
                "equity": {"value": assets / 2},
            },
            "cash_flow_statement": {
                "net_cash_flow_from_operating_activities": {"value": net_income + 10},
                "capital_expenditure": {"value": -5},
            },
        },
    }


def test_available_date_uses_filing_date():
    flat = flatten_financials(pd.DataFrame([sample_record()]), lag_days=60)
    assert flat.loc[0, "available_date"] == pd.Timestamp("2024-05-10")
    assert flat.loc[0, "availability_source"] == "filing_date"


def test_flatten_prefers_requested_ticker_over_payload_tickers_list():
    row = sample_record()
    row["ticker"] = "GOOGL"
    row["tickers"] = ["GOOG", "GOOGL"]

    flat = flatten_financials(pd.DataFrame([row]))

    assert flat.loc[0, "ticker"] == "GOOGL"


def test_available_date_fallback_uses_end_date_plus_lag():
    flat = flatten_financials(pd.DataFrame([sample_record(filing_date=None)]), lag_days=60)
    assert flat.loc[0, "available_date"] == pd.Timestamp("2024-05-30")
    assert flat.loc[0, "availability_source"] == "end_date_plus_lag"


def test_point_in_time_daily_forward_fill_no_backfill():
    flat = flatten_financials(pd.DataFrame([sample_record()]))
    dates = pd.date_range("2024-05-01", "2024-05-15", freq="B")
    daily = fundamentals_to_daily(flat, dates, ["AAPL"])
    before = daily["revenues"].loc[pd.Timestamp("2024-05-09"), "AAPL"]
    after = daily["revenues"].loc[pd.Timestamp("2024-05-10"), "AAPL"]
    assert np.isnan(before)
    assert after == 1000


def test_basic_fundamental_factor_values():
    flat = flatten_financials(pd.DataFrame([sample_record()]))
    dates = pd.date_range("2024-05-10", "2024-05-14", freq="B")
    daily = fundamentals_to_daily(flat, dates, ["AAPL"])
    close = pd.DataFrame({"AAPL": [10.0, 11.0, 12.0]}, index=dates)
    factors = build_fundamental_factors(daily, close)
    assert factors["earnings_yield"].iloc[0, 0] == 200 / (10 * 100)
    assert factors["gross_margin"].iloc[0, 0] == 400 / 1000


def test_build_ttm_financials_sums_latest_four_known_quarters():
    raw = pd.DataFrame([
        quarterly_record("2023-03-31", "2023-05-01", 100, 10, 1000),
        quarterly_record("2023-06-30", "2023-08-01", 200, 20, 1100),
        quarterly_record("2023-09-30", "2023-11-01", 300, 30, 1200),
        quarterly_record("2023-12-31", "2024-02-01", 400, 40, 1300),
        quarterly_record("2024-03-31", "2024-05-01", 500, 50, 1400),
    ])
    flat = flatten_financials(raw)

    ttm = build_ttm_financials(flat)

    assert np.isnan(ttm.loc[2, "revenues"])
    assert ttm.loc[3, "revenues"] == 1000
    assert ttm.loc[3, "net_income"] == 100
    assert ttm.loc[3, "assets"] == 1300
    assert ttm.loc[3, "free_cash_flow"] == 140 - 20
    assert ttm.loc[4, "revenues"] == 1400


def test_ttm_fundamentals_forward_fill_from_filing_date():
    raw = pd.DataFrame([
        quarterly_record("2023-03-31", "2023-05-01", 100, 10, 1000),
        quarterly_record("2023-06-30", "2023-08-01", 200, 20, 1100),
        quarterly_record("2023-09-30", "2023-11-01", 300, 30, 1200),
        quarterly_record("2023-12-31", "2024-02-01", 400, 40, 1300),
    ])
    ttm = build_ttm_financials(flatten_financials(raw))
    dates = pd.date_range("2024-01-29", "2024-02-05", freq="B")

    daily = fundamentals_to_daily(ttm, dates, ["AAPL"])

    assert np.isnan(daily["revenues"].loc[pd.Timestamp("2024-01-31"), "AAPL"])
    assert daily["revenues"].loc[pd.Timestamp("2024-02-01"), "AAPL"] == 1000


def _fiscal_reports():
    periods = pd.period_range("2023Q1", periods=9, freq="Q")
    ends = periods.to_timestamp(how="end").normalize()
    return pd.DataFrame({
        "ticker": "A", "end_date": ends, "available_date": ends + pd.Timedelta(days=30),
        "fiscal_year": periods.year, "fiscal_period": [f"Q{quarter}" for quarter in periods.quarter],
        "revenues": np.arange(1., 10.), "net_income": np.arange(1., 10.),
        "operating_cash_flow": 10., "capex": 2., "assets": np.arange(100., 109.),
    })


def test_strict_ttm_does_not_bridge_quarantined_quarter_and_recovers():
    flat = _fiscal_reports().drop(index=4)  # Quarantine 2024 Q1 only.
    legacy = build_ttm_financials(flat)
    strict = build_ttm_financials(flat, require_consecutive_quarters=True)
    assert "ttm_window_valid" not in legacy
    assert legacy.revenues.iloc[4] == 2 + 3 + 4 + 6
    assert strict.revenues.iloc[3] == 1 + 2 + 3 + 4
    assert strict.revenues.iloc[4:7].isna().all()
    assert strict.free_cash_flow.iloc[4:7].isna().all()
    assert strict.revenues.iloc[7] == 6 + 7 + 8 + 9
    assert strict.assets.iloc[4] == 105
    assert strict.ttm_continuity_basis.iloc[4:7].eq("nonquarterly_dates").all()
    assert strict.attrs["ttm_continuity_audit"]["valid_windows"] == 2
    assert strict.attrs["ttm_continuity_audit"]["invalid_windows"] == 6
    # Adding later reports does not retroactively discard earlier valid history.
    prefix = build_ttm_financials(flat.iloc[:4], require_consecutive_quarters=True)
    pd.testing.assert_frame_equal(prefix, strict.iloc[:4], check_flags=False)
    dates = pd.DatetimeIndex(strict.available_date)
    daily = fundamentals_to_daily(strict, dates, ["A"])
    assert daily["revenues"].iloc[4, 0] == 10  # Existing known-value policy.
    assert "ttm_window_valid" not in daily and "ttm_continuity_basis" not in daily


def test_strict_ttm_checks_fiscal_sequence_and_partial_metadata():
    flat = _fiscal_reports().iloc[:4].copy()
    flat.loc[3, "fiscal_period"] = "Q1"  # Fiscal calendar transition/reset.
    result = build_ttm_financials(flat, require_consecutive_quarters=True)
    assert np.isnan(result.revenues.iloc[-1])
    assert result.ttm_continuity_basis.iloc[-1] == "nonconsecutive_fiscal"
    flat.loc[3, "fiscal_period"] = None
    result = build_ttm_financials(flat, require_consecutive_quarters=True)
    assert result.ttm_continuity_basis.iloc[-1] == "invalid_fiscal_metadata"


def test_strict_ttm_allows_rollover_53_week_calendar_and_date_only_fallback():
    flat = _fiscal_reports().iloc[:4].copy()
    flat["end_date"] = pd.to_datetime(["2023-09-30", "2023-12-30", "2024-04-06", "2024-07-06"])
    flat["available_date"] = flat.end_date + pd.Timedelta(days=30)
    flat["fiscal_year"] = [2023, 2023, 2024, 2024]
    flat["fiscal_period"] = ["Q3", "Q4", "Q1", "Q2"]
    result = build_ttm_financials(flat, require_consecutive_quarters=True)
    assert result.ttm_window_valid.iloc[-1]
    assert result.ttm_continuity_basis.iloc[-1] == "fiscal"
    assert result.revenues.iloc[-1] == 10
    fallback = build_ttm_financials(flat.drop(columns=["fiscal_year", "fiscal_period"]),
                                     require_consecutive_quarters=True)
    assert fallback.ttm_continuity_basis.iloc[-1] == "calendar_fallback"
    assert fallback.revenues.iloc[-1] == 10
