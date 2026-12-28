import numpy as np
import pandas as pd
import pytest

from factor_pipeline.fundamental_factors import TTM_FLOW_COLS, flatten_financials, build_ttm_financials, fundamentals_to_daily, build_fundamental_factors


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


def test_daily_grouping_preserves_duplicate_report_order_and_missing_securities():
    dates = pd.date_range("2024-01-01", periods=4)
    flat = pd.DataFrame({
        "ticker": ["10002", "10001", "10002", "10001", "10001"],
        "available_date": pd.to_datetime(["2024-01-02", "2024-01-02", "2024-01-03", "2024-01-02", "2024-01-04"]),
        "assets": [20., 10., 30., 11., 15.],
        "revenues": [2., 1., np.nan, np.nan, 4.],
    })
    original = flat.copy(deep=True)
    daily = fundamentals_to_daily(flat, dates, ["10001", "99999", "10002"])
    np.testing.assert_allclose(daily["assets"]["10001"], [np.nan, 11., 11., 15.], equal_nan=True)
    np.testing.assert_allclose(daily["assets"]["10002"], [np.nan, 20., 30., 30.], equal_nan=True)
    np.testing.assert_allclose(daily["revenues"]["10001"], [np.nan, 1., 1., 4.], equal_nan=True)
    np.testing.assert_allclose(daily["revenues"]["10002"], [np.nan, 2., 2., 2.], equal_nan=True)
    assert daily["assets"]["99999"].isna().all()
    pd.testing.assert_frame_equal(flat, original)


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


def test_ccm_company_change_does_not_mix_ttm_or_forward_fill_past_link_end():
    flat = pd.DataFrame([
        {"ticker": "10001", "gvkey": "000001", "end_date": "2023-03-31",
         "available_date": "2023-05-01", "revenues": 100., "assets": 1000.,
         "link_start_date": pd.NaT, "link_end_date": "2024-01-02"},
        {"ticker": "10001", "gvkey": "000001", "end_date": "2023-06-30",
         "available_date": "2023-08-01", "revenues": 200., "assets": 1100.,
         "link_start_date": pd.NaT, "link_end_date": "2024-01-02"},
        {"ticker": "10001", "gvkey": "000002", "end_date": "2023-09-30",
         "available_date": "2024-01-04", "revenues": 500., "assets": 5000.,
         "link_start_date": "2024-01-04", "link_end_date": pd.NaT},
    ])
    ttm = build_ttm_financials(flat, min_quarters=2)
    assert ttm.loc[1, "revenues"] == 300.
    assert np.isnan(ttm.loc[2, "revenues"])
    dates = pd.bdate_range("2024-01-01", "2024-01-05")
    daily = fundamentals_to_daily(ttm, dates, ["10001"])
    assert "gvkey" not in daily and "link_start_date" not in daily
    np.testing.assert_allclose(daily["assets"]["10001"], [1100., 1100., np.nan, 5000., 5000.], equal_nan=True)
    assert daily["revenues"]["10001"].iloc[2:].isna().all()


def test_ccm_reentry_does_not_reuse_prior_segment_quarters():
    flat = pd.DataFrame([
        {"ticker": "10001", "gvkey": "000001", "end_date": "2023-03-31",
         "available_date": "2023-05-01", "revenues": 100.,
         "link_start_date": "2020-01-01", "link_end_date": "2023-08-01"},
        {"ticker": "10001", "gvkey": "000001", "end_date": "2023-09-30",
         "available_date": "2023-11-01", "revenues": 500.,
         "link_start_date": "2023-10-01", "link_end_date": pd.NaT},
    ])
    ttm = build_ttm_financials(flat, min_quarters=2)
    assert ttm["revenues"].isna().all()


@pytest.mark.parametrize("min_quarters", [1, 4])
def test_ambiguous_fundq_period_stops_stale_values_and_ttm_until_four_clean_periods(min_quarters):
    ends = pd.date_range("2022-03-31", periods=9, freq="QE-DEC")
    available = pd.to_datetime([
        "2022-05-01", "2022-08-01", "2022-11-01", "2023-02-01", "2023-05-01",
        "2023-08-01", "2023-11-01", "2024-02-01", "2024-05-01",
    ])
    flat = pd.DataFrame({
        "ticker": "10001", "gvkey": "001001", "end_date": ends, "available_date": available,
        "assets": [1000. + i for i in range(9)],
        "fundq_ambiguous": [False] * 4 + [True] + [False] * 4,
    })
    for col in TTM_FLOW_COLS:
        flat[col] = [10. + i for i in range(9)]
    flat["operating_cash_flow"] = [100. + i for i in range(9)]
    flat["capex"] = -1.
    flat.loc[4, ["assets", *TTM_FLOW_COLS]] = np.nan
    flat.loc[6, "assets"] = np.nan  # Ordinary missing values retain the existing fill rule.
    ttm = build_ttm_financials(flat, min_quarters=min_quarters)
    assert ttm["ttm_fundq_ambiguous"].tolist() == [False] * 4 + [True] * 4 + [False]
    assert ttm.loc[4:7, [*TTM_FLOW_COLS, "free_cash_flow"]].isna().all().all()
    assert ttm.loc[8, "revenues"] == 66.
    assert ttm.loc[8, "free_cash_flow"] == 422.

    dates = pd.date_range("2023-04-30", "2024-05-02")
    daily = fundamentals_to_daily(ttm, dates, ["10001"])
    assert "fundq_ambiguous" not in daily and "ttm_fundq_ambiguous" not in daily
    assert daily["revenues"].loc["2023-04-30", "10001"] == 46.
    assert daily["assets"].loc["2023-04-30", "10001"] == 1003.
    assert daily["assets"].loc["2023-05-01":"2023-07-31", "10001"].isna().all()
    assert daily["assets"].loc["2023-08-01", "10001"] == 1005.
    assert daily["assets"].loc["2023-11-01", "10001"] == 1005.
    for col in [*TTM_FLOW_COLS, "free_cash_flow"]:
        assert daily[col].loc["2023-05-01":"2024-04-30", "10001"].isna().all()
    assert daily["revenues"].loc["2024-05-01", "10001"] == 66.
    assert daily["free_cash_flow"].loc["2024-05-01", "10001"] == 422.


def test_quarantine_barrier_overrides_accidental_values_but_does_not_look_ahead():
    dates = pd.date_range("2024-01-01", periods=6)
    flat = pd.DataFrame({
        "ticker": ["10001"] * 4,
        "available_date": [dates[0], dates[2], dates[3], dates[4]],
        "assets": [100., 999., np.nan, 120.],
        "revenues": [10., 999., np.nan, 12.],
        "fundq_ambiguous": [False, True, False, False],
    })
    daily = fundamentals_to_daily(flat, dates, ["10001"])
    np.testing.assert_allclose(daily["assets"]["10001"], [100., 100., np.nan, np.nan, 120., 120.], equal_nan=True)
    np.testing.assert_allclose(daily["revenues"]["10001"], [10., 10., np.nan, np.nan, 12., 12.], equal_nan=True)
