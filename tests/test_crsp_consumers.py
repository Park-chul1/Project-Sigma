"""Exercise PERMNO identity across saved data, models, and broker boundaries."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from backtests.close_to_next_open_daily import load_daily_price_panels, load_processed_inputs
from factor_pipeline.saved_targets import load_pipeline_target_weights, load_wrds_closing_prices
from scripts.run_dynamic_factor_pipeline import load_pipeline_data


@pytest.fixture
def crsp_inputs(tmp_path):
    dates = pd.bdate_range("2024-01-02", periods=2)
    ids = [str(10000 + i) for i in range(5)]
    pd.DataFrame({"date": dates}).to_csv(tmp_path / "dates.csv", index=False)
    pd.DataFrame({
        "ticker": ids, "symbol": list("ABCDE"), "list_date": dates[0],
        "delisted_utc": pd.NaT, "source": "crsp_wrds",
    }).to_csv(tmp_path / "tickers.csv", index=False)
    pd.DataFrame({"factor": ["momentum"]}).to_csv(tmp_path / "factor_names.csv", index=False)
    pd.DataFrame({
        "ticker": [int(t) for t in ids], "from_date": dates[0],
        "thru_date": pd.NaT, "source": "crsp_wrds",
    }).to_parquet(tmp_path / "nasdaq_membership.parquet", index=False)
    pd.DataFrame([
        {"date": date, "ticker": int(ticker), "close": 10. + i, "raw_close": 100. + i,
         "market_cap": (i + 1) * 1e8, "source": "crsp_wrds"}
        for date in dates for i, ticker in enumerate(ids)
    ]).to_parquet(tmp_path / "daily_bars.parquet", index=False)
    np.save(tmp_path / "X.npy", np.ones((2, 5, 1)))
    np.save(tmp_path / "r.npy", np.ones((2, 5)) * .01)
    np.save(tmp_path / "factor_returns.npy", np.ones((2, 1)) * .01)
    np.save(tmp_path / "tradable_mask.npy", np.tile([False, True, True, True, True], (2, 1)))
    np.save(tmp_path / "terminal_return_mask.npy", np.zeros((2, 5), dtype=bool))
    np.save(tmp_path / "weights.npy", np.tile([0., .25, .25, -.25, -.25], (2, 1)))
    (tmp_path / "pipeline_summary.json").write_text(json.dumps({
        "data_policy": {"source": "crsp_wrds", "fundamentals_link_method": "historical_cusip"},
    }))
    pd.DataFrame({
        "factor": ["momentum"], "kept": [True], "raw_finite_ratio": [1.],
        "processed_finite_ratio": [1.], "finite_dates": [2],
    }).to_csv(tmp_path / "factor_diagnostics_preprocessed.csv", index=False)
    return tmp_path, dates, ids


def test_numeric_permnos_align_across_models_and_raw_price_panels(crsp_inputs):
    path, dates, ids = crsp_inputs
    dynamic = load_pipeline_data(path)
    processed = load_processed_inputs(path)
    assert dynamic[4] == processed["tickers"] == ids
    assert processed["ticker_metadata"]["ticker"].tolist() == ids
    panels = load_daily_price_panels(path / "daily_bars.parquet", dates, ids)
    assert panels["raw_close"].loc[dates[-1]].to_dict() == dict(zip(ids, range(100, 105)))


def test_saved_crsp_targets_map_permnos_to_symbols_and_raw_prices(crsp_inputs):
    path, _, _ = crsp_inputs
    symbols, weights = load_pipeline_target_weights(path)
    assert symbols == list("BCDE")
    np.testing.assert_array_equal(weights, [.25, .25, -.25, -.25])
    assert load_wrds_closing_prices(path, symbols) == dict(zip(symbols, range(101, 105)))


def test_dynamic_consumer_rejects_old_metadata_with_crsp_bars(crsp_inputs):
    path, _, _ = crsp_inputs
    metadata = pd.read_csv(path / "tickers.csv")
    metadata["source"] = "compustat_wrds"
    metadata.to_csv(path / "tickers.csv", index=False)
    with pytest.raises(ValueError, match="CRSP/WRDS"):
        load_pipeline_data(path)


def test_output_validation_accepts_aligned_crsp_permnos(crsp_inputs, capsys):
    from tools.validate_outputs import main

    path, _, _ = crsp_inputs
    assert main([str(path)]) == 0
    assert capsys.readouterr().out.rstrip().endswith("PASS")


@pytest.mark.parametrize("problem, expected", [
    ("rank", "invalid array rank"),
    ("factor_dates", "factor_returns time dimension"),
    ("source", "exclusively from CRSP/WRDS"),
    ("summary", "summary does not identify CRSP/WRDS"),
    ("ids", "one unique PERMNO per X security column"),
    ("mask", "bottom-20% market-cap exclusion"),
])
def test_output_validation_fails_closed_on_stale_or_misaligned_outputs(crsp_inputs, problem, expected, capsys):
    from tools.validate_outputs import main

    path, _, _ = crsp_inputs
    if problem == "rank":
        np.save(path / "X.npy", np.ones(2))
    elif problem == "factor_dates":
        np.save(path / "factor_returns.npy", np.ones((1, 1)))
    elif problem == "source":
        bars = pd.read_parquet(path / "daily_bars.parquet")
        bars["source"] = "compustat_wrds"
        bars.to_parquet(path / "daily_bars.parquet", index=False)
    elif problem == "summary":
        (path / "pipeline_summary.json").write_text(json.dumps({"data_policy": {"source": "massive"}}))
    elif problem == "ids":
        metadata = pd.read_csv(path / "tickers.csv")
        metadata.loc[0, "ticker"] = metadata.loc[1, "ticker"]
        metadata.to_csv(path / "tickers.csv", index=False)
    elif problem == "mask":
        np.save(path / "tradable_mask.npy", np.ones((2, 5), dtype=bool))
    assert main([str(path)]) == 1
    assert expected in capsys.readouterr().out


def test_dynamic_pipeline_uses_crsp_inputs_and_requested_output_directory(crsp_inputs, monkeypatch):
    import scripts.run_dynamic_factor_pipeline as pipeline

    path, _, ids = crsp_inputs
    output = path / "dynamic"
    (path / "fundamental_link_audit").mkdir()
    (path / "fundamental_link_audit" / "links.csv").write_text("ticker,gvkey\n10001,001001\n")
    (output / "fundamental_link_audit").mkdir(parents=True)
    (output / "fundamental_link_audit" / "stale_ccm_evidence.csv").write_text("old")
    monkeypatch.setattr("sys.argv", [
        "run_dynamic_factor_pipeline.py", "--input-dir", str(path), "--output-dir", str(output),
        "--fundamentals-link-method", "historical_cusip",
    ])
    pipeline.main()
    assert pd.read_csv(output / "tickers.csv", dtype={"ticker": str})["ticker"].tolist() == ids
    blended = np.load(output / "factor_returns.npy")
    assert blended.shape == (2, 1)
    assert np.isfinite(blended).all()
    np.testing.assert_array_equal(np.load(path / "factor_returns.npy"), np.ones((2, 1)) * .01)
    summary = json.loads((output / "dynamic_factor_summary.json").read_text())
    assert all(str(output) in filename for filename in summary["saved_files"])
    assert summary["fundamentals_link_method"] == "historical_cusip"
    assert (output / "fundamental_link_audit" / "links.csv").read_text() == "ticker,gvkey\n10001,001001\n"
    assert not (output / "fundamental_link_audit" / "stale_ccm_evidence.csv").exists()
