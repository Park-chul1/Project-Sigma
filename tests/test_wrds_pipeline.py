"""Exercise the actual pipeline entry point with deterministic WRDS fixtures."""
from contextlib import nullcontext
from types import SimpleNamespace
import json
import sys

import numpy as np
import pandas as pd
import pytest

from scripts import run_clean_pipeline
from factor_pipeline.fundamental_factors import build_fundamental_factors


@pytest.mark.parametrize("link_method", ["ccm", "historical_cusip"])
@pytest.mark.parametrize("fundamentals_state", ["valid", "empty", "unusable"])
def test_pipeline_writes_aligned_nasdaq_policy_and_delisting_returns(tmp_path, monkeypatch, link_method, fundamentals_state):
    dates = pd.bdate_range("2024-01-02", periods=65)
    ids = [str(10001 + i) for i in range(10)]
    membership = pd.DataFrame({
        "ticker": ids, "from_date": pd.Timestamp("2020-01-01"),
        "thru_date": pd.NaT, "source": "crsp_wrds",
    })
    metadata = pd.DataFrame({
        "ticker": ids, "symbol": [f"S{i}" for i in range(10)],
        "delisted_utc": [pd.NaT] * 9 + [dates[49] + pd.Timedelta(days=1)], "source": "crsp_wrds",
        "delistingdt": [pd.NaT] * 9 + [dates[49]], "delret": [np.nan] * 9 + [0.15],
    }).iloc[::-1].reset_index(drop=True)
    rows = []
    for day, date in enumerate(dates):
        for i, ticker in enumerate(ids):
            price = 30 + i + day * (i + 1) * .01 + np.sin(day * .1 + i) * .2
            rows.append({
                "date": date, "ticker": ticker, "open": price * .995,
                "high": price * 1.01, "low": price * .98, "close": price,
                "adj_close": price, "raw_close": price * 2, "volume": 100_000 + 100 * day + i,
                "market_cap": (i + 1) * 1e8, "source": "crsp_wrds",
            })
    bars = pd.DataFrame(rows)
    financials = pd.DataFrame({
        "ticker": ids, "end_date": pd.Timestamp("2023-09-30"),
        "available_date": pd.Timestamp("2023-11-15"), "timeframe": "quarterly",
        "equity": [(i + 1) ** 2 * 1e8 for i in range(10)],
    })
    if fundamentals_state == "empty":
        financials = pd.DataFrame()
    elif fundamentals_state == "unusable":
        financials["equity"] = np.nan
    links = pd.DataFrame({
        "ticker": ids, "gvkey": [str(1000 + i) for i in range(10)],
        "link_start_date": pd.Timestamp("2020-01-01"), "link_end_date": pd.NaT,
        "match_method": link_method,
    })
    # The same names change market-cap rank without changing their identities.
    bars.loc[bars["date"].ge(dates[30]) & bars["ticker"].eq(ids[0]), "market_cap"] = 2e9
    connections = []
    def client(**kwargs):
        connections.append(kwargs)
        return nullcontext(SimpleNamespace(link_audit={"links": links, "summary": {"accepted_intervals": len(links)}}))
    monkeypatch.setattr(run_clean_pipeline, "WRDSClient", client)
    monkeypatch.setattr(run_clean_pipeline, "download_nasdaq_membership", lambda *args: membership)
    monkeypatch.setattr(run_clean_pipeline, "download_security_metadata", lambda *args: metadata)
    monkeypatch.setattr(run_clean_pipeline, "download_daily_bars", lambda *args: bars)
    monkeypatch.setattr(run_clean_pipeline, "download_fundamentals", lambda *args, **kwargs: financials)
    out = tmp_path / "processed"
    out.mkdir()
    np.save(out / "weights.npy", np.ones((len(dates), len(ids))))
    monkeypatch.setattr(sys, "argv", [
        "run_clean_pipeline.py", "--start", str(dates[0].date()), "--end", str(dates[-1].date()),
        "--out-dir", str(out), "--cache-dir", str(tmp_path / "cache"),
        "--min-names", "3", "--max-factor-corr", "0", "--refresh",
        "--fundamentals-link-method", link_method,
        "--run-diagnostics", "--diagnostics-lambdas", "1e-4",
        "--diagnostics-output-dir", str(out / "diagnostics"),
    ])
    if fundamentals_state != "valid":
        with pytest.raises(ValueError, match="refusing to publish a price-only model"):
            run_clean_pipeline.main()
        assert (out / "weights.npy").exists()
        assert not (out / "X.npy").exists()
        assert not list(tmp_path.glob("processed.backup-*"))
        return
    run_clean_pipeline.main()
    assert pd.read_csv(out / "tickers.csv", dtype={"ticker": str})["ticker"].tolist() == ids
    assert connections[0]["refresh_cache"] is True
    assert connections[0]["use_cache"] is True
    assert connections[0]["fundamentals_link_method"] == link_method
    mask = np.load(out / "tradable_mask.npy")
    assert not mask[:30, :2].any()
    assert mask[30:, 0].all()
    assert not mask[30:, 1:3].any()
    assert not mask[50:, 9].any()
    returns = np.load(out / "r.npy")
    assert returns[49, 9] == pytest.approx(.15)
    assert (out / "corporate_action_audit.csv").exists()
    assert np.isnan(returns[50:, 9]).all()
    summary = json.loads((out / "pipeline_summary.json").read_text())
    assert summary["data_policy"]["source"] == "crsp_wrds"
    assert summary["data_policy"]["bottom_market_cap_fraction"] == .2
    assert summary["data_policy"]["fundamentals_link_method"] == link_method
    assert summary["n_fundamental_factors_kept"] > 0
    assert "book_to_market" in summary["kept_fundamental_factors"]
    assert summary["fundamental_link_audit"]["linked_eligible_security_day_fraction"] == 1.
    assert (out / "fundamental_link_audit" / "links.csv").exists()
    assert (out / "fundamental_factor_coverage.csv").exists()
    assert (out / "nasdaq_membership.parquet").exists()
    assert (out / "daily_bars.parquet").exists()
    assert not (out / "weights.npy").exists()
    backups = list(tmp_path.glob("processed.backup-*"))
    assert len(backups) == 1
    assert (backups[0] / "weights.npy").exists()
    assert np.load(out / "terminal_return_mask.npy")[49, 9]
    diagnostics = json.loads((out / "diagnostics" / "diagnostics_summary.json").read_text())
    assert diagnostics["output_dir"] == str(out / "diagnostics")
    assert not (backups[0] / "diagnostics").exists()


def test_failed_refresh_keeps_previous_dataset_and_targets(tmp_path, monkeypatch):
    out = tmp_path / "processed"
    out.mkdir()
    (out / "pipeline_summary.json").write_text('{"source": "old"}')
    np.save(out / "weights.npy", np.array([[1., -1.]]))
    def failed_build(args, stage):
        (stage / "daily_bars.parquet").write_bytes(b"partial download")
        raise RuntimeError("WRDS unavailable")
    monkeypatch.setattr(run_clean_pipeline, "run_pipeline", failed_build)
    monkeypatch.setattr(sys, "argv", ["run_clean_pipeline.py", "--out-dir", str(out), "--refresh"])
    with pytest.raises(RuntimeError, match="WRDS unavailable"):
        run_clean_pipeline.main()
    assert (out / "pipeline_summary.json").read_text() == '{"source": "old"}'
    assert (out / "weights.npy").exists()
    assert not (out / "daily_bars.parquet").exists()
    assert not list(tmp_path.glob(".processed.build-*"))
    assert not list(tmp_path.glob("processed.backup-*"))


def test_publication_failure_restores_previous_directory(tmp_path, monkeypatch):
    stage, destination = tmp_path / "stage", tmp_path / "output"
    stage.mkdir()
    destination.mkdir()
    (destination / "old.txt").write_text("previous")
    original_rename = type(stage).rename
    def fail_stage(self, target):
        if self == stage:
            raise OSError("publish failure")
        return original_rename(self, target)
    monkeypatch.setattr(type(stage), "rename", fail_stage)
    with pytest.raises(OSError, match="publish failure"):
        run_clean_pipeline.publish_output(stage, destination)
    assert (destination / "old.txt").read_text() == "previous"
    assert not list(tmp_path.glob("output.backup-*"))


def test_fundamental_valuation_uses_daily_cap_instead_of_split_adjusted_price():
    index = pd.DatetimeIndex(["2024-01-02"])
    fund = {"net_income": pd.DataFrame({"A": [20.]}, index=index),
            "shares_diluted": pd.DataFrame({"A": [10.]}, index=index)}
    close = pd.DataFrame({"A": [5.]}, index=index)
    cap = pd.DataFrame({"A": [100.]}, index=index)
    factors = build_fundamental_factors(fund, close, market_cap=cap)
    assert factors["earnings_yield"].iloc[0, 0] == .2


def test_link_coverage_counts_effective_eligible_days_without_double_counting(tmp_path):
    dates = pd.bdate_range("2024-01-02", periods=3)
    tickers = [str(10000 + i) for i in range(5)]
    eligible = pd.DataFrame(True, index=dates, columns=tickers)
    eligible["10000"] = False
    tradable = eligible.copy()
    tradable.loc[dates[-1], "10002"] = False
    links = pd.DataFrame({
        "ticker": ["10001", "10001", "10002"],
        "gvkey": ["001001", "001001", "001002"],
        "link_start_date": [dates[0], dates[1], pd.NaT],
        "link_end_date": [dates[1], dates[1], pd.NaT],
    })
    summary = run_clean_pipeline.save_link_audit(
        {"links": links}, tmp_path, dates, tickers, eligible, tradable, "historical_cusip",
        market_cap=pd.DataFrame(np.tile([1., 2., 3., 4., 5.], (3, 1)), index=dates, columns=tickers),
    )
    assert summary["eligible_security_days"] == 12
    assert summary["linked_eligible_security_days"] == 5
    assert summary["tradable_security_days"] == 11
    assert summary["linked_tradable_security_days"] == 4
    assert summary["linked_eligible_market_cap_fraction"] == pytest.approx(13 / 42)
    assert summary["linked_tradable_market_cap_fraction"] == pytest.approx(10 / 39)
    coverage = pd.read_csv(tmp_path / "fundamental_link_audit" / "coverage_by_date.csv")
    assert coverage["linked_eligible_securities"].tolist() == [2, 2, 1]
    assert coverage["linked_tradable_securities"].tolist() == [2, 2, 0]
