import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from factor_pipeline.volatility_research import volatility_targets
from scripts import check_previous_volatility_rankings as diagnostic


@pytest.fixture
def followthrough_inputs(tmp_path):
    root, baseline, out = (tmp_path / name for name in ("input", "baseline", "output"))
    root.mkdir()
    signal = pd.Timestamp("2024-12-31")
    dates = pd.bdate_range("2024-11-01", "2025-02-14", name="date")
    position = dates.get_loc(signal)
    ids = [f"{i:06d}_01" for i in range(1, 18)]
    close = pd.DataFrame({security: 20 * np.exp(np.cumsum(.002 + .01 * np.sin(np.arange(len(dates)) / (i + 2))))
                          for i, security in enumerate(ids)}, index=dates)
    close.loc[dates[position + 2], ids[0]] = np.nan
    close.loc[dates[position - 1], ids[3]] = np.nan
    metadata = pd.DataFrame({"ticker": ids, "delisted_utc": pd.NaT})
    metadata.loc[1, "delisted_utc"] = dates[position + 3]
    bars = close.rename_axis(columns="ticker").stack(dropna=False).rename("adj_close").reset_index()
    bars["source"] = "compustat_wrds"
    bars.to_parquet(root / "daily_bars.parquet", index=False, row_group_size=100)
    metadata.to_csv(root / "tickers.csv", index=False)
    pd.DataFrame({"date": dates}).to_csv(root / "dates.csv", index=False)
    (root / "pipeline_summary.json").write_text(json.dumps({"data_policy": {"source": "compustat_wrds"}}))
    hashes = {}
    for horizon, offset in ((5, 0), (20, 6)):
        directory = baseline / f"h{horizon}"
        directory.mkdir(parents=True)
        ranking = pd.DataFrame({
            "date": str(signal.date()), "security": ids[offset:offset + 11],
            "symbol": [f"SYM{i}" for i in range(11)], "rv_past": .4,
            "pred_log_expansion": np.linspace(1, 0, 11),
            "pred_geometric_expansion": np.exp(np.linspace(1, 0, 11)),
            "pred_geometric_rv": .4 * np.exp(np.linspace(1, 0, 11)),
        })
        path = directory / "latest_research_ranking.csv"
        ranking.to_csv(path, index=False)
        hashes[str(horizon)] = hashlib.sha256(path.read_bytes()).hexdigest()
        (directory / "experiment_manifest.json").write_text(json.dumps({
            "horizon": horizon, "lookback": 20, "as_of": "2024-12-31", "expansion_threshold": 1.5,
        }))
    provenance = tmp_path / "provenance.json"
    provenance.write_text(json.dumps({"parameters": {"lookback": 20, "expansion_threshold": 1.5},
        "previous_rank_followthrough": {"signal_date": "2024-12-31", "ranking_sha256": hashes}}))
    return root, baseline, out, provenance, close, metadata, signal


def test_original_selection_and_exact_target_rules_with_missing_and_termination(followthrough_inputs):
    root, baseline, out, provenance, close, metadata, signal = followthrough_inputs
    report = diagnostic.run(root, baseline, provenance, out)
    result = pd.read_csv(out / "previous_rank_followthrough.csv")
    assert len(result) == 20
    assert report["selected_unique_securities"] == 16
    assert report["selected_price_rows_read"] == 16 * 41
    for horizon, offset in ((5, 0), (20, 6)):
        selection = result.loc[result.horizon.eq(horizon)]
        expected_ids = list(close.columns[offset:offset + 10])
        assert selection.security.tolist() == expected_ids
        assert selection.original_rank.tolist() == list(range(1, 11))
        adjusted = close.copy()
        event = metadata.delisted_utc.iloc[1]
        adjusted.loc[adjusted.index >= event, close.columns[1]] = np.nan
        labels = volatility_targets(adjusted, horizon=horizon, lookback=20)
        for output_name, target_name in [("actual_rv_future", "rv_future"),
                                         ("new_snapshot_rv_past", "rv_past"),
                                         ("actual_expansion_ratio", "expansion_ratio")]:
            np.testing.assert_allclose(selection[output_name], labels[target_name].loc[signal, expected_ids],
                                       rtol=1e-12, atol=1e-12, equal_nan=True)
    h5 = result.loc[result.horizon.eq(5)].set_index("original_rank")
    assert not h5.loc[1, "expansion_observed"]
    assert "incomplete_or_invalid_future_prices" in h5.loc[1, "missing_reason"]
    assert h5.loc[2, "termination_in_future_window"]
    assert not h5.loc[2, "future_volatility_observed"]
    assert not h5.loc[4, "past_volatility_observed"]
    assert h5.loc[4, "future_volatility_observed"]
    assert np.isnan(h5.loc[4, "expanded_at_threshold"])
    summary = report["summary"][0]
    assert summary["selected_count"] == 10 and summary["observed_outcome_count"] == 7
    assert summary["missing_outcome_count"] == 3
    assert any("snapshot" in item.lower() for item in report["limitations"])


def test_ranking_hash_must_match_before_reading_new_prices(followthrough_inputs, monkeypatch):
    root, baseline, out, provenance, *_ = followthrough_inputs
    path = baseline / "h5/latest_research_ranking.csv"
    path.write_text(path.read_text() + "\n")
    monkeypatch.setattr(diagnostic, "_project_prices", lambda *args: pytest.fail("Read outcomes before validating frozen selection"))
    with pytest.raises(ValueError, match="hash differs"):
        diagnostic.run(root, baseline, provenance, out)
    assert not out.exists()


def test_projection_keeps_only_prespecified_ids_and_dates(followthrough_inputs):
    root, _, _, _, close, _, _ = followthrough_inputs
    dates, securities = close.index[5:10], [close.columns[0], close.columns[2]]
    selected, count = diagnostic._project_prices(root / "daily_bars.parquet", dates, securities)
    assert count == 10
    pd.testing.assert_frame_equal(selected, close.loc[dates, securities])


def test_duplicate_selected_prices_are_rejected(followthrough_inputs):
    root, baseline, out, provenance, _, _, signal = followthrough_inputs
    path = root / "daily_bars.parquet"
    bars = pd.read_parquet(path)
    duplicate = bars.loc[bars.date.eq(signal) & bars.ticker.eq("000001_01")]
    pd.concat([bars, duplicate], ignore_index=True).to_parquet(path, index=False)
    with pytest.raises(ValueError, match="Duplicate selected"):
        diagnostic.run(root, baseline, provenance, out)


def test_immature_future_window_remains_unobserved(followthrough_inputs):
    root, baseline, out, provenance, close, _, signal = followthrough_inputs
    dates = close.index[:close.index.get_loc(signal) + 8]
    pd.DataFrame({"date": dates}).to_csv(root / "dates.csv", index=False)
    report = diagnostic.run(root, baseline, provenance, out)
    result = pd.read_csv(out / "previous_rank_followthrough.csv")
    h20 = result.loc[result.horizon.eq(20)]
    assert not h20.future_window_mature.any()
    assert not h20.expansion_observed.any()
    assert h20.label_end.isna().all()
    assert h20.expanded_at_threshold.isna().all()
    assert report["summary"][1]["observed_only_expansion_rate"] is None
