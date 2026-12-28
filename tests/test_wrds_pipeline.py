"""Exercise the actual pipeline entry point with deterministic WRDS fixtures."""
from contextlib import nullcontext
import json
import sys

import numpy as np
import pandas as pd
import pytest

from scripts import run_clean_pipeline
from factor_pipeline.fundamental_factors import build_fundamental_factors
from factor_pipeline.panel import bars_long_to_panel


def test_pipeline_writes_aligned_nasdaq_policy_and_delisting_returns(tmp_path, monkeypatch):
    dates = pd.bdate_range("2024-01-02", periods=65)
    ids = [f"{i + 1:06d}_01" for i in range(10)]
    membership = pd.DataFrame({
        "ticker": ids, "from_date": pd.Timestamp("2020-01-01"),
        "thru_date": pd.NaT, "source": "compustat_wrds",
    })
    metadata = pd.DataFrame({
        "ticker": ids, "symbol": [f"S{i}" for i in range(10)],
        "delisted_utc": [pd.NaT] * 9 + [dates[50]], "source": "compustat_wrds",
    }).iloc[::-1].reset_index(drop=True)
    rows = []
    for day, date in enumerate(dates):
        for i, ticker in enumerate(ids):
            price = 30 + i + day * (i + 1) * .01 + np.sin(day * .1 + i) * .2
            rows.append({
                "date": date, "ticker": ticker, "open": price * .995,
                "high": price * 1.01, "low": price * .98, "close": price,
                "adj_close": price, "raw_close": price * 2, "volume": 100_000 + 100 * day + i,
                "market_cap": (i + 1) * 1e8, "source": "compustat_wrds",
            })
    bars = pd.DataFrame(rows)
    # The same names change market-cap rank without changing their identities.
    bars.loc[bars["date"].ge(dates[30]) & bars["ticker"].eq(ids[0]), "market_cap"] = 2e9
    monkeypatch.setattr(run_clean_pipeline, "WRDSClient", lambda **kwargs: nullcontext(object()))
    monkeypatch.setattr(run_clean_pipeline, "download_nasdaq_membership", lambda *args: membership)
    monkeypatch.setattr(run_clean_pipeline, "download_security_metadata", lambda *args: metadata)
    monkeypatch.setattr(run_clean_pipeline, "download_daily_bars", lambda *args: bars)
    monkeypatch.setattr(run_clean_pipeline, "download_fundamentals", lambda *args, **kwargs: pd.DataFrame())
    out = tmp_path / "processed"
    out.mkdir()
    np.save(out / "weights.npy", np.ones((len(dates), len(ids))))
    monkeypatch.setattr(sys, "argv", [
        "run_clean_pipeline.py", "--start", str(dates[0].date()), "--end", str(dates[-1].date()),
        "--out-dir", str(out), "--cache-dir", str(tmp_path / "cache"),
        "--min-names", "3", "--max-factor-corr", "0",
    ])
    run_clean_pipeline.main()
    assert pd.read_csv(out / "tickers.csv")["ticker"].tolist() == ids
    mask = np.load(out / "tradable_mask.npy")
    assert not mask[:30, :2].any()
    assert mask[30:, 0].all()
    assert not mask[30:, 1:3].any()
    assert not mask[50:, 9].any()
    returns = np.load(out / "r.npy")
    assert returns[49, 9] == -.5
    assert np.isnan(returns[50:, 9]).all()
    summary = json.loads((out / "pipeline_summary.json").read_text())
    assert summary["data_policy"]["source"] == "compustat_wrds"
    assert summary["data_policy"]["bottom_market_cap_fraction"] == .2
    assert (out / "nasdaq_membership.parquet").exists()
    assert (out / "daily_bars.parquet").exists()
    assert not (out / "weights.npy").exists()
    assert np.load(out / "terminal_return_mask.npy")[49, 9]


def test_fundamental_valuation_uses_daily_cap_instead_of_split_adjusted_price():
    index = pd.DatetimeIndex(["2024-01-02"])
    fund = {"net_income": pd.DataFrame({"A": [20.]}, index=index),
            "shares_diluted": pd.DataFrame({"A": [10.]}, index=index)}
    close = pd.DataFrame({"A": [5.]}, index=index)
    cap = pd.DataFrame({"A": [100.]}, index=index)
    factors = build_fundamental_factors(fund, close, market_cap=cap)
    assert factors["earnings_yield"].iloc[0, 0] == .2


@pytest.mark.parametrize("ambiguity_policy", ["error", "drop"])
@pytest.mark.parametrize("stream", [False, True])
def test_data_only_writes_research_inputs_without_dense_panels_or_estimation(tmp_path, monkeypatch, ambiguity_policy, stream):
    ticker = "000001_01"
    membership = pd.DataFrame({
        "ticker": [ticker], "from_date": [pd.Timestamp("2020-01-01")],
        "thru_date": [pd.NaT], "source": ["compustat_wrds"],
    })
    metadata = pd.DataFrame({"ticker": [ticker], "symbol": ["S1"], "source": ["compustat_wrds"]})
    # Unsorted intraday timestamps must produce the same normalized date axis
    # as the full pipeline, including a session with no valid closing price.
    bars = pd.DataFrame({
        "ticker": [ticker] * 3,
        "date": pd.to_datetime(["2024-01-04 16:00", "2024-01-02 16:00", "2024-01-03 16:00"]),
        "adj_close": [12., 10., np.nan], "source": "compustat_wrds",
        "volume": 100., "market_cap": 1000.,
    })
    expected_dates = bars_long_to_panel(bars, [ticker])["adj_close"].index
    flat = pd.DataFrame({
        "ticker": [ticker] * 4,
        "end_date": pd.to_datetime(["2023-03-31", "2023-06-30", "2023-09-30", "2023-12-31"]),
        "available_date": pd.to_datetime(["2023-05-01", "2023-08-01", "2023-11-01", "2024-02-01"]),
        "revenues": [1., 2., 3., 4.], "timeframe": "quarterly",
        "fiscal_year": 2023, "fiscal_period": ["Q1", "Q2", "Q3", "Q4"],
    })
    flat.attrs["ambiguity_audit"] = {"policy": ambiguity_policy, "ambiguous_rows": 2,
                                     "ambiguous_periods": 1, "omitted_rows": 2 if ambiguity_policy == "drop" else 0}
    monkeypatch.setattr(run_clean_pipeline, "WRDSClient", lambda **kwargs: nullcontext(object()))
    monkeypatch.setattr(run_clean_pipeline, "download_nasdaq_membership", lambda *args: membership)
    monkeypatch.setattr(run_clean_pipeline, "download_security_metadata", lambda *args: metadata)
    monkeypatch.setattr(run_clean_pipeline, "download_daily_bars", lambda *args: bars)
    monkeypatch.setattr(run_clean_pipeline, "iter_daily_bars", lambda *args: iter([bars.iloc[:1], bars.iloc[1:]]))
    def download_financials(*args, **kwargs):
        assert kwargs["duplicate_policy"] == ambiguity_policy
        kwargs["ambiguity_audit"](pd.DataFrame({"gvkey": ["000001"], "audit": ["fixture"]}))
        return flat
    monkeypatch.setattr(run_clean_pipeline, "download_fundamentals", download_financials)

    def forbidden(*args, **kwargs):
        pytest.fail("data-only mode allocated a dense panel or estimated return factors")

    for name in ("bars_long_to_panel", "fundamentals_to_daily", "build_exposure_tensor", "estimate_factor_returns"):
        monkeypatch.setattr(run_clean_pipeline, name, forbidden)
    out = tmp_path / "data_only"
    monkeypatch.setattr(sys, "argv", ["run_clean_pipeline.py", "--data-only", "--out-dir", str(out),
                                      "--ambiguous-fundamentals", ambiguity_policy] + (["--stream-daily-bars"] if stream else []))
    run_clean_pipeline.main()
    stored_dates = pd.DatetimeIndex(pd.to_datetime(pd.read_csv(out / "dates.csv")["date"]), name="date")
    pd.testing.assert_index_equal(stored_dates, expected_dates)
    for name in ("nasdaq_membership.parquet", "daily_bars.parquet", "financials_flat.parquet", "financials_ttm.parquet", "tickers.csv"):
        assert (out / name).exists()
    expected_bars = bars.sort_values(["date", "ticker"]).reset_index(drop=True) if stream else bars
    pd.testing.assert_frame_equal(pd.read_parquet(out / "daily_bars.parquet"), expected_bars)
    ttm = pd.read_parquet(out / "financials_ttm.parquet")
    assert ttm.revenues.iloc[-1] == 10.
    assert ttm.revenues.iloc[:3].isna().all()
    summary = json.loads((out / "pipeline_summary.json").read_text())
    assert summary["artifact_scope"] == "research_source_data_only"
    assert summary["data_policy"]["source"] == "compustat_wrds"
    assert summary["n_dates"] == 3
    assert summary["n_financial_rows_model"] == 4
    assert summary["return_factor_estimation_performed"] is False
    processing = summary["financial_processing"]
    assert processing["require_consecutive_quarters"] is (ambiguity_policy == "drop")
    assert processing["ambiguity"] == flat.attrs["ambiguity_audit"]
    if ambiguity_policy == "drop":
        assert "ttm_window_valid" in ttm
        assert not ttm.ttm_window_valid.iloc[:3].any() and ttm.ttm_window_valid.iloc[-1]
        assert processing["ttm_continuity_audit"]
    assert (out / "financials_ambiguous_periods.csv").exists()
    assert not list(out.glob("*.npy"))


@pytest.mark.parametrize("existing", ["pipeline_summary.json", "X.npy"])
def test_data_only_refuses_to_mix_new_source_data_with_existing_outputs(tmp_path, monkeypatch, existing):
    out = tmp_path / "existing"
    out.mkdir()
    marker = out / existing
    marker.write_bytes(b"preserve existing results")

    def forbidden(**kwargs):
        pytest.fail("WRDS connection attempted before existing-output validation")

    monkeypatch.setattr(run_clean_pipeline, "WRDSClient", forbidden)
    monkeypatch.setattr(sys, "argv", ["run_clean_pipeline.py", "--data-only", "--out-dir", str(out)])
    with pytest.raises(ValueError, match="new output directory"):
        run_clean_pipeline.main()
    assert marker.read_bytes() == b"preserve existing results"


@pytest.mark.parametrize("invalid_field", ["adj_close", "volume", "market_cap"])
@pytest.mark.parametrize("stream", [False, True])
def test_data_only_fails_before_writing_unusable_source_prices(tmp_path, monkeypatch, invalid_field, stream):
    ticker = "000001_01"
    membership = pd.DataFrame({"ticker": [ticker], "source": ["compustat_wrds"]})
    bars = pd.DataFrame({"ticker": [ticker], "date": [pd.Timestamp("2024-01-02")],
                         "adj_close": [10.], "volume": [100.], "market_cap": [1000.], "source": ["compustat_wrds"]})
    bars[invalid_field] = np.nan
    monkeypatch.setattr(run_clean_pipeline, "WRDSClient", lambda **kwargs: nullcontext(object()))
    monkeypatch.setattr(run_clean_pipeline, "download_nasdaq_membership", lambda *args: membership)
    monkeypatch.setattr(run_clean_pipeline, "download_security_metadata", lambda *args: membership)
    monkeypatch.setattr(run_clean_pipeline, "download_daily_bars", lambda *args: bars)
    monkeypatch.setattr(run_clean_pipeline, "iter_daily_bars", lambda *args: iter([bars]))
    def forbidden(*args, **kwargs):
        pytest.fail("Fundamental download reached despite unusable price inputs")
    monkeypatch.setattr(run_clean_pipeline, "download_fundamentals", forbidden)
    out = tmp_path / "unusable"
    monkeypatch.setattr(sys, "argv", ["run_clean_pipeline.py", "--data-only", "--out-dir", str(out)] + (["--stream-daily-bars"] if stream else []))
    with pytest.raises(ValueError, match="No source rows with positive finite"):
        run_clean_pipeline.main()
    assert not (out / "daily_bars.parquet").exists()
    assert not (out / "pipeline_summary.json").exists()


def test_streaming_daily_bars_sorts_across_companies_and_months_atomically(tmp_path, monkeypatch):
    rows = pd.DataFrame({
        "date": pd.to_datetime(["2024-02-01", "2024-01-02", "2024-02-01", "2024-01-02"]),
        "ticker": ["A", "A", "B", "B"], "adj_close": [10., 11., 12., 13.],
        "volume": 100., "market_cap": 1000., "source": "compustat_wrds",
    })
    batches = [rows.iloc[:2].copy(), rows.iloc[2:].copy()]
    for batch in batches:
        batch.attrs["price_processing"] = {"source_rows": 2, "price_missing_policy": "unchanged"}
    monkeypatch.setattr(run_clean_pipeline, "iter_daily_bars", lambda *args: iter(batches))
    count, dates, audit = run_clean_pipeline._stream_daily_bars(None, None, None, None, tmp_path)
    assert count == 4 and len(dates) == 2 and audit["source_rows"] == 4
    expected = rows.sort_values(["date", "ticker"]).reset_index(drop=True)
    pd.testing.assert_frame_equal(pd.read_parquet(tmp_path / "daily_bars.parquet"), expected)
    original = (tmp_path / "daily_bars.parquet").read_bytes()
    def interrupted(*args):
        yield batches[0]
        raise RuntimeError("interrupted source")
    monkeypatch.setattr(run_clean_pipeline, "iter_daily_bars", interrupted)
    with pytest.raises(RuntimeError, match="interrupted source"):
        run_clean_pipeline._stream_daily_bars(None, None, None, None, tmp_path)
    assert (tmp_path / "daily_bars.parquet").read_bytes() == original
    assert not list(tmp_path.glob(".daily-bars-*"))
    monkeypatch.setattr(run_clean_pipeline, "iter_daily_bars", lambda *args: iter([batches[0], batches[0]]))
    with pytest.raises(ValueError, match="Duplicate security/date"):
        run_clean_pipeline._stream_daily_bars(None, None, None, None, tmp_path)
    assert (tmp_path / "daily_bars.parquet").read_bytes() == original
