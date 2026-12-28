"""Independent checks for matched-cohort comparison and date-weighted statistics."""
import json

import numpy as np
import pandas as pd
import pytest

from scripts.compare_volatility_research import (
    align_predictions, summarize_metrics, calendar_audit, evaluation_bounds, run,
    PREDICTION_COLUMNS, _eligible_for_comparison, _read_prediction_window,
    select_evaluation_dates,
)
from factor_pipeline.volatility_research import evaluate


def _predictions():
    dates = pd.to_datetime(["2024-01-02"] * 3 + ["2024-01-03"] * 3)
    return pd.DataFrame({
        "date": dates, "security": ["A", "B", "C"] * 2,
        "label_end": dates + pd.Timedelta(days=10),
        "log_expansion": [.2, .4, .6, .1, .3, .5],
        "expansion_ratio": np.exp([.2, .4, .6, .1, .3, .5]),
        "pred_persistence": 0., "pred_price": [.1, .2, .3, .4, .5, .6],
        "pred_full": [.2, .3, .4, .5, .6, .7],
    })


def test_alignment_removes_incomplete_rows_for_both_horizons_and_every_model():
    h5 = _predictions()
    h20 = _predictions().iloc[::-1].copy()
    # Mature H5 row must be excluded when H20's longer future window is missing.
    h20.loc[2, "log_expansion"] = np.nan
    # A missing model prediction also cannot change one model's evaluation cohort.
    h5.loc[5, "pred_full"] = np.nan
    result = align_predictions({5: h5, 20: h20})
    expected_keys = h5.iloc[[0, 1, 3, 4]][["date", "security"]].reset_index(drop=True)
    pd.testing.assert_frame_equal(result[5][["date", "security"]], expected_keys)
    pd.testing.assert_frame_equal(result[20][["date", "security"]], expected_keys)
    assert len(result[5]) == len(result[20]) == 4
    h20.loc[1, "pred_price"] = np.nan
    # Only one name on January 2: the entire date must leave both horizons.
    result = align_predictions({5: h5, 20: h20})
    assert result[5].date.nunique() == 1
    assert result[5].date.iloc[0] == pd.Timestamp("2024-01-03")


def test_duplicate_observations_are_rejected():
    frame = _predictions()
    with pytest.raises(ValueError, match="Duplicate"):
        align_predictions({5: pd.concat([frame, frame.head(1)]), 20: frame})


@pytest.mark.parametrize("chunksize", [1, 2, 4, 200000])
@pytest.mark.parametrize("first,last", [(None, None), ("2024-01-03", None),
                                       (None, "2024-01-02"), ("2025-01-01", None)])
def test_chunked_prediction_reader_matches_full_read_with_excluded_categories(tmp_path, chunksize, first, last):
    frame = _predictions().assign(rv_past=.2, rv_future=.3, fit_cutoff="2024-01-02",
                                   max_training_label_end="2023-12-29")
    frame.loc[0, "security"] = "ONLY_EARLY"
    frame.loc[4, "security"] = "ONLY_LATE"
    frame.loc[2, "pred_full"] = np.nan
    frame.loc[5, ["label_end", "rv_future", "log_expansion", "expansion_ratio"]] = [pd.NaT, np.nan, np.nan, np.nan]
    # Order is deliberately interleaved: a boundary may split a date, and later
    # chunks may return to an earlier date. Counts must use distinct date sets.
    frame = frame.iloc[[4, 1, 5, 0, 3, 2]]
    path = tmp_path / "predictions.csv"
    frame.to_csv(path, index=False)
    first, last = evaluation_bounds(first, last)
    full = pd.read_csv(path, usecols=PREDICTION_COLUMNS, dtype={"security": "category"},
                       parse_dates=["date", "label_end", "fit_cutoff", "max_training_label_end"])
    expected = select_evaluation_dates(full, first, last)
    actual, original_counts, selected_counts = _read_prediction_window(path, 5, first, last, chunksize)
    pd.testing.assert_frame_equal(actual, expected, check_exact=True)
    def counts(data):
        return {"prediction_rows": len(data), "complete_rows": int(_eligible_for_comparison(data).sum()),
                "prediction_dates": data.date.nunique()}
    assert original_counts == counts(full)
    assert selected_counts == counts(expected)
    pd.testing.assert_frame_equal(evaluate(actual), evaluate(expected), check_exact=True)


@pytest.mark.parametrize("invalid_field,value,error", [
    ("max_training_label_end", "2024-01-02", "training label maturity violation"),
    ("fit_cutoff", "2024-01-03", "prediction precedes fit"),
])
def test_chunked_prediction_reader_validates_excluded_history(tmp_path, invalid_field, value, error):
    frame = _predictions().assign(rv_past=.2, rv_future=.3, fit_cutoff="2024-01-02",
                                   max_training_label_end="2023-12-29")
    # A later chunk contains the invalid row, and its date is outside the window.
    frame.loc[0, invalid_field] = value
    frame = frame.iloc[[3, 4, 5, 1, 2, 0]]
    path = tmp_path / "invalid.csv"
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError, match=f"H20 {error}"):
        _read_prediction_window(path, 20, pd.Timestamp("2024-01-03"), chunksize=2)


def test_macro_statistics_weight_dates_equally_and_define_lift_unambiguously():
    rows = []
    for date, n, universe, full_top, mae in [
        ("2024-01-02", 100, .1, .4, .6),
        ("2024-01-03", 1000, .3, .6, .2),
    ]:
        for model, error, top in [("pred_persistence", 1., np.nan),
                                  ("pred_price", .8, universe),
                                  ("pred_full", mae, full_top)]:
            rows.append({"horizon": 5, "date": pd.Timestamp(date), "model": model,
                         "n": n, "log_mae": error, "rank_ic": np.nan if model == "pred_persistence" else .2,
                         "top_decile_expansion_rate": top, "universe_expansion_rate": universe})
    summary = summarize_metrics(pd.DataFrame(rows), ["horizon"]).set_index("model")
    assert summary.loc["pred_full", "log_mae"] == pytest.approx(.4)
    assert summary.loc["pred_full", "log_mae_delta_vs_persistence"] == pytest.approx(-.6)
    assert summary.loc["pred_full", "log_mae_delta_vs_price"] == pytest.approx(-.4)
    assert summary.loc["pred_full", "log_mae_reduction_vs_persistence"] == pytest.approx(.6)
    # Ratio of macro means = .5/.2 = 2.5; mean daily ratio would incorrectly be 3.
    assert summary.loc["pred_full", "top_decile_lift"] == pytest.approx(2.5)
    assert summary.loc["pred_full", "evaluated_rows"] == 1100
    assert summary.loc["pred_full", "n_dates"] == 2
    assert np.isnan(summary.loc["pred_persistence", "top_decile_lift"])


def test_calendar_audit_checks_requested_edges_and_exchange_holidays(tmp_path):
    pytest.importorskip("exchange_calendars")
    # July 4 is closed; July 3 is a short but valid session and deliberately missing.
    pd.DataFrame({"date": ["2024-07-05"]}).to_csv(tmp_path / "dates.csv", index=False)
    (tmp_path / "pipeline_summary.json").write_text(json.dumps({"params": {"start": "2024-07-03", "end": "2024-07-05"}}))
    result = calendar_audit(tmp_path)
    assert result["status"] == "calendar_mismatch"
    assert result["expected_sessions"] == 2
    assert result["missing_sessions"] == ["2024-07-03"]
    assert result["unexpected_sessions"] == []


def test_calendar_requested_holiday_and_weekend_boundaries(tmp_path):
    pytest.importorskip("exchange_calendars")
    pd.DataFrame({"date": ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"]}).to_csv(tmp_path / "dates.csv", index=False)
    (tmp_path / "pipeline_summary.json").write_text(json.dumps({"params": {"start": "2024-01-01", "end": "2024-01-06"}}))
    result = calendar_audit(tmp_path)
    assert result["status"] == "verified"
    assert result["expected_sessions"] == 4
    assert result["missing_sessions"] == result["unexpected_sessions"] == []


def _write_completed_runs(tmp_path):
    source = tmp_path / "input"
    source.mkdir()
    pd.DataFrame({"ticker": ["A", "B", "C"], "delisted_utc": [None, None, "2024-06-01"]}).to_csv(source / "tickers.csv", index=False)
    pd.DataFrame({"date": ["2024-01-02", "2024-01-03"]}).to_csv(source / "dates.csv", index=False)
    (source / "pipeline_summary.json").write_text(json.dumps({"params": {"start": "2024-01-02", "end": "2024-01-03"}}))
    for horizon in [5, 20]:
        folder = tmp_path / f"h{horizon}"
        folder.mkdir()
        manifest = {"horizon": horizon, "source": "compustat_wrds", "as_of": "2024-01-31", "lookback": 20,
                    "alpha": .01, "min_coverage": .5, "min_train_sessions": 252,
                    "test_sessions": 21, "expansion_threshold": 1.5}
        (folder / "experiment_manifest.json").write_text(json.dumps(manifest))
        frame = _predictions().assign(rv_past=.2, rv_future=.3, fit_cutoff="2024-01-02",
                                      max_training_label_end="2023-12-29")
        if horizon == 20:
            frame.loc[2, ["log_expansion", "rv_future"]] = np.nan
        frame.to_csv(folder / "walk_forward_predictions.csv", index=False)
        evaluate(frame).to_csv(folder / "metrics_by_date.csv", index=False)
        pd.DataFrame({"year": [2024], "termination_status": ["confirmed_termination"],
                      "eligible_rows": [2], "labeled_rows": [1], "mature_rows": [2],
                      "mature_missing_future": [1], "missing_past": [0]}).to_csv(folder / "label_coverage_by_year_termination.csv", index=False)
    return source


def test_completed_runs_produce_comparison_and_coverage_artifacts(tmp_path):
    source = _write_completed_runs(tmp_path)
    output = tmp_path / "comparison"
    report = run(tmp_path / "h5", tmp_path / "h20", source, output)
    assert report["shared_complete_rows"] == 5
    assert report["shared_dates"] == 2
    assert (output / "comparison.png").stat().st_size > 1000
    summary = pd.read_csv(output / "common_metrics_summary.csv")
    assert summary.evaluated_rows.eq(5).all()
    coverage = pd.read_csv(output / "label_coverage_audit.csv")
    assert set(coverage.audit_scope) == {"all_eligible_sessions", "out_of_sample_prediction_sessions"}
    assert json.loads((output / "comparison_manifest.json").read_text())["source"] == "compustat_wrds"
    assert report["evaluation_counts"] == report["original_counts"]
    assert report["evaluation_window"]["requested_start_inclusive"] is None
    assert not (output / "source_label_coverage_audit.csv").exists()


@pytest.mark.parametrize("first,last,expected_rows,expected_date", [
    ("2024-01-03", None, 3, "2024-01-03"),
    (None, "2024-01-02", 2, "2024-01-02"),
    ("2024-01-02", "2024-01-02", 2, "2024-01-02"),
])
def test_evaluation_window_filters_both_cohorts_and_preserves_source_forecasts(
        tmp_path, first, last, expected_rows, expected_date):
    source = _write_completed_runs(tmp_path)
    output = tmp_path / "comparison_slice"
    # Freeze source bytes: comparing a date slice must not refit or alter runs.
    source_files = {p: p.read_bytes() for h in [5, 20] for p in (tmp_path / f"h{h}").iterdir()}
    report = run(tmp_path / "h5", tmp_path / "h20", source, output,
                 evaluation_start=first, evaluation_end=last)
    assert report["shared_complete_rows"] == expected_rows
    assert report["shared_dates"] == 1
    assert report["shared_first_date"] == report["shared_last_date"] == expected_date
    assert report["original_counts"][5]["prediction_rows"] == 6
    assert report["evaluation_counts"][5]["prediction_rows"] == 3
    assert report["evaluation_window"]["requested_start_inclusive"] == first
    assert report["evaluation_window"]["requested_end_inclusive"] == last
    daily = pd.read_csv(output / "common_metrics_by_date.csv")
    assert daily.date.eq(expected_date).all()
    assert daily.n.eq(expected_rows).all()
    original = pd.read_csv(output / "original_horizon_metrics_summary.csv")
    assert original.n_dates.eq(1).all()
    # The longer horizon still has one missing label on January 2 only.
    assert original.loc[original.horizon.eq(5), "evaluated_rows"].eq(3).all()
    assert original.loc[original.horizon.eq(20), "evaluated_rows"].eq(expected_rows).all()
    audit = pd.read_csv(output / "label_coverage_audit.csv")
    assert set(audit.audit_scope) == {"out_of_sample_prediction_sessions"}
    assert audit.groupby("horizon").eligible_rows.sum().eq(3).all()
    full_source_audit = pd.read_csv(output / "source_label_coverage_audit.csv")
    assert set(full_source_audit.audit_scope) == {"all_eligible_sessions"}
    # Future labels ending beyond the signal-date end remain evaluable; no
    # artificial missing labels are introduced by the comparison window.
    assert source_files == {p: p.read_bytes() for p in source_files}


@pytest.mark.parametrize("first,last", [
    ("2025-01-02", "2025-01-01"), ("invalid", None),
    ("NaT", None), ("2025-01-01T12:00", None),
    (None, "2025-01-01T00:00Z"),
])
def test_invalid_evaluation_dates_are_rejected(first, last):
    with pytest.raises(ValueError, match="evaluation_"):
        evaluation_bounds(first, last)


def test_empty_evaluation_period_fails_before_writing_outputs(tmp_path):
    source = _write_completed_runs(tmp_path)
    output = tmp_path / "empty_comparison"
    with pytest.raises(ValueError, match="no predictions"):
        run(tmp_path / "h5", tmp_path / "h20", source, output,
            evaluation_start="2025-01-01")
    assert not output.exists()
