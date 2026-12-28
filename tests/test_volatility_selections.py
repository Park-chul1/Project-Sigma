import numpy as np
import pandas as pd
import pytest

from scripts.summarize_volatility_selections import summarize


def fixture_predictions():
    records = []
    for day, n in [("2024-12-31", 12), ("2025-01-02", 20), ("2025-01-03", 30)]:
        for i in range(n):
            ratio = 2. if i < 5 else 1.
            records.append(dict(date=day, security=f"s{i:03d}", label_end="2025-02-28",
                                rv_past=.2, log_expansion=np.log(ratio), expansion_ratio=ratio,
                                pred_persistence=0., pred_price=-float(i), pred_full=-float(i)))
    return pd.DataFrame(records)


def test_chunk_boundary_date_weighting_and_filter(tmp_path):
    path = tmp_path / "p.csv"
    fixture_predictions().to_csv(path, index=False)
    small = summarize(path, start="2025-01-01", chunksize=3)
    large = summarize(path, start="2025-01-01", chunksize=1000)
    assert small == large
    assert small["evaluated_complete_rows"] == 50
    assert small["evaluated_dates"] == 2
    rows = {(r["model"], r["selection"]): r for r in small["summary"]}
    top = rows["full", "top10"]
    assert top["expansion_rate"] == .5
    assert top["universe_expansion_rate"] == pytest.approx((5/20 + 5/30)/2)
    assert rows["full", "top_decile"]["expansion_rate"] == 1.
    assert summarize(path, start="2025-01-02", end="2025-01-02")["evaluated_dates"] == 1


def test_finite_cohort_ties_and_immature_labels(tmp_path):
    data = fixture_predictions().query("date == '2025-01-02'").copy()
    data.loc[data.index[0], "label_end"] = None
    data.loc[data.index[1], "pred_price"] = np.nan
    data.loc[data.index[2], "log_expansion"] = np.nan
    data["pred_full"] = 0.
    data.loc[data.index[:6], "pred_full"] = 1.
    path = tmp_path / "p.csv"
    data.to_csv(path, index=False)
    result = summarize(path, chunksize=2)
    assert result["evaluated_complete_rows"] == 17
    rows = {(r["model"], r["selection"]): r for r in result["summary"]}
    assert rows["full", "top10"]["expansion_rate"] == .2
    assert rows["full", "top_decile"]["expansion_rate"] == 1.


def test_completely_tied_model_has_no_selection_claim(tmp_path):
    data = fixture_predictions()
    data["pred_full"] = 0.
    path = tmp_path / "p.csv"
    data.to_csv(path, index=False)
    result = summarize(path, chunksize=7)
    for row in result["summary"]:
        if row["model"] == "full":
            assert row["n_dates"] == 3
            assert row["n_selection_dates"] == 0
            assert row["n_unranked_dates"] == 3
            assert row["expansion_rate"] is None
            assert row["lift"] is None
        else:
            assert row["n_selection_dates"] == 3
    for row in result["ex_ante_summary"]:
        if row["model"] == "full":
            assert row["n_dates"] == row["n_unranked_dates"] == 3
            assert row["n_selection_dates"] == row["n_selected"] == 0
            assert row["coverage_fraction"] is None
            assert row["conditional_expansion_rate_among_observed"] is None
            assert row["universe_coverage_fraction"] == 1.


def test_reject_unordered_and_duplicate_rows(tmp_path):
    data = fixture_predictions()
    path = tmp_path / "p.csv"
    data.iloc[::-1].to_csv(path, index=False)
    with pytest.raises(ValueError, match="ordered"):
        summarize(path, chunksize=10)
    pd.concat([data.iloc[:1], data]).to_csv(path, index=False)
    with pytest.raises(ValueError, match="Duplicate"):
        summarize(path, chunksize=3)
    data.to_csv(path, index=False)
    with pytest.raises(ValueError, match="No complete"):
        summarize(path, start="2026-01-01")


def missing_top_prediction_fixture():
    data = fixture_predictions().query("date == '2025-01-02'").iloc[:11].copy().reset_index(drop=True)
    data["expansion_ratio"] = 1.
    data["log_expansion"] = 0.
    # Rank 1 has no future target; rank 11 expands. Complete-case ranking
    # promotes rank 11 into the top 10, but selection at forecast time cannot.
    data.loc[0, ["expansion_ratio", "log_expansion"]] = np.nan
    data.loc[10, ["expansion_ratio", "log_expansion"]] = [2., np.log(2.)]
    return data


def _row(result, key="ex_ante_summary", selection="top10"):
    return next(row for row in result[key] if row["model"] == "full" and row["selection"] == selection)


def test_ex_ante_ranks_before_filtering_missing_future_targets(tmp_path):
    path = tmp_path / "p.csv"
    missing_top_prediction_fixture().to_csv(path, index=False)
    result = summarize(path, chunksize=2)
    legacy = _row(result, "summary")
    assert result["evaluated_complete_rows"] == 10
    assert legacy["mean_selected"] == 10
    assert legacy["expansion_rate"] == .1
    row = _row(result)
    assert row["candidate_rows"] == 11
    assert row["n_selected"] == row["mean_selected"] == 10
    assert row["observed_target_count"] == 9
    assert row["missing_target_count"] == 1
    assert row["coverage_fraction"] == .9
    assert row["known_expansion_fraction_of_all_selected"] == 0.
    assert row["conditional_expansion_rate_among_observed"] == 0.
    assert row["universe_coverage_fraction"] == pytest.approx(10 / 11)
    assert row["universe_known_expansion_fraction_of_all_candidates"] == pytest.approx(1 / 11)
    assert row["universe_conditional_expansion_rate_among_observed"] == .1
    assert _row(result, selection="top_decile")["coverage_fraction"] == .5
    assert _row(result, "ex_ante_by_year") == {"year": 2025, **row}
    assert "unknown outcomes" in result["ex_ante_policy"]["missing_targets"]


def test_ex_ante_excludes_missing_past_rv_and_immature_dates_only(tmp_path):
    data = missing_top_prediction_fixture()
    past_missing = data.iloc[[10]].copy()
    past_missing["security"] = "past_missing"
    past_missing["rv_past"] = np.nan
    past_missing[["pred_price", "pred_full"]] = 100.
    immature = data.copy()
    immature["date"] = "2025-01-03"
    immature["label_end"] = None
    path = tmp_path / "p.csv"
    pd.concat([data, past_missing, immature], ignore_index=True).to_csv(path, index=False)
    result = summarize(path, chunksize=3)
    # The legacy complete cohort deliberately retains its original rv_past
    # policy; only the newly added ex-ante cohort excludes this extra row.
    assert result["evaluated_complete_rows"] == 11
    assert _row(result, "summary")["expansion_rate"] == .1
    assert result["evaluated_dates"] == 1
    assert _row(result)["n_dates"] == 1
    assert _row(result)["candidate_rows"] == 11
    assert _row(result)["observed_target_count"] == 9
    assert _row(result)["known_expansion_count"] == 0


def test_ex_ante_zero_observed_date_is_retained_for_coverage_not_conditional_rate(tmp_path):
    data = missing_top_prediction_fixture()
    unobserved = data.copy()
    unobserved["date"] = "2025-01-03"
    unobserved[["log_expansion", "expansion_ratio"]] = np.nan
    path = tmp_path / "p.csv"
    pd.concat([data, unobserved], ignore_index=True).to_csv(path, index=False)
    result = summarize(path, chunksize=4)
    assert result["evaluated_dates"] == 1
    row = _row(result)
    assert row["n_dates"] == row["n_selection_dates"] == 2
    assert row["n_selected"] == 20
    assert row["observed_target_count"] == 9
    assert row["missing_target_count"] == 11
    assert row["coverage_fraction"] == .45
    assert row["n_observed_target_dates"] == row["n_selection_dates_without_observed_targets"] == 1
    assert row["conditional_expansion_rate_among_observed"] == 0.
    assert row["n_universe_observed_target_dates"] == 1
    assert row["universe_coverage_fraction"] == pytest.approx(5 / 11)
    assert row["universe_conditional_expansion_rate_among_observed"] == .1


def test_ex_ante_target_requires_both_fields_and_empty_selection_outcomes_are_null(tmp_path):
    data = fixture_predictions().query("date == '2025-01-02'").copy()
    # Keep complete, lower-ranked rows so the original summary remains defined.
    data.loc[data.index[:5], "log_expansion"] = np.nan
    data.loc[data.index[5:10], "expansion_ratio"] = np.nan
    path = tmp_path / "p.csv"
    data.to_csv(path, index=False)
    result = summarize(path, chunksize=3)
    row = _row(result)
    assert row["n_selected"] == row["missing_target_count"] == 10
    assert row["observed_target_count"] == row["n_observed_target_dates"] == 0
    assert row["n_selection_dates_without_observed_targets"] == 1
    assert row["coverage_fraction"] == row["known_expansion_fraction_of_all_selected"] == 0.
    assert row["conditional_expansion_rate_among_observed"] is None


def test_ex_ante_fractions_are_date_weighted_when_selection_sizes_differ(tmp_path):
    data = missing_top_prediction_fixture()
    short = data.iloc[:2].copy()
    short["date"] = "2025-01-03"
    short[["log_expansion", "expansion_ratio"]] = [np.log(2.), 2.]
    path = tmp_path / "p.csv"
    pd.concat([data, short], ignore_index=True).to_csv(path, index=False)
    result = summarize(path, chunksize=2)
    row = _row(result)
    assert row["n_selected"] == 12
    assert row["observed_target_count"] == 11
    assert row["mean_selected"] == 6
    assert row["coverage_fraction"] == .95  # (.9 + 1) / 2, not 11 / 12.
    assert row["known_expansion_fraction_of_all_selected"] == .5  # (0 / 10 + 2 / 2) / 2.
    assert row["conditional_expansion_rate_among_observed"] == .5
