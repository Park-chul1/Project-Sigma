"""Paired date-block inference checks on deliberately small synthetic panels."""
import json

import numpy as np
import pandas as pd
import pytest

from scripts.bootstrap_volatility_comparison import (
    bootstrap, circular_block_indices, paired_statistic, prepare_metrics, run,
)


def fixture(n_dates=80):
    rows = []
    for i, date in enumerate(pd.bdate_range("2025-01-02", periods=n_dates)):
        for horizon in (5, 20):
            for model, mae, ic, top in [
                ("pred_persistence", .8, np.nan, np.nan),
                ("pred_price", .5, .2, .3),
                ("pred_full", .4, .25, .34),
            ]:
                rows.append(dict(date=date, horizon=horizon, model=model, n=100 + i,
                                 log_mae=mae, rank_ic=ic, top_decile_expansion_rate=top,
                                 universe_expansion_rate=.15 if horizon == 5 else .18))
    return pd.DataFrame(rows)


def test_constant_paired_differences_give_exact_constant_intervals():
    result = bootstrap(fixture(), replicates=200)
    expected = {"full_minus_price_log_mae": -.1,
                "full_vs_price_log_mae_relative_reduction": .2,
                "full_minus_price_rank_ic": .05,
                "full_minus_price_top_decile_expansion_rate": .04,
                "full_vs_persistence_log_mae_relative_reduction": .5}
    assert len(result["results"]) == 20
    for row in result["results"]:
        assert row["estimate"] == pytest.approx(expected[row["metric"]])
        assert row["interval_2_5_percent"] == pytest.approx(expected[row["metric"]])
        assert row["interval_97_5_percent"] == pytest.approx(expected[row["metric"]])
        assert row["usable_replicates"] == 200
        assert row["paired_finite_dates"] == 80


def test_shuffle_determinism_and_shared_draws_across_horizons():
    frame = fixture()
    # Matching nonconstant daily effects across H5/H20 expose unpaired draws.
    frame.loc[frame.model.eq("pred_full"), "log_mae"] += np.tile(np.arange(80).repeat(2) * .001, 1)
    result = bootstrap(frame, replicates=100)
    shuffled = bootstrap(frame.sample(frac=1, random_state=17), replicates=100)
    assert result == shuffled
    rows = pd.DataFrame(result["results"])
    for (_, _), group in rows.groupby(["block_length", "metric"]):
        np.testing.assert_allclose(group.estimate, group.estimate.iloc[0])
        np.testing.assert_allclose(group.interval_2_5_percent, group.interval_2_5_percent.iloc[0])
        np.testing.assert_allclose(group.interval_97_5_percent, group.interval_97_5_percent.iloc[0])
    reverse = bootstrap(frame, block_lengths=(60, 20), replicates=100)
    key = lambda row: (row["block_length"], row["horizon"], row["metric"])
    assert sorted(result["results"], key=key) == sorted(reverse["results"], key=key)


def test_relative_reduction_is_ratio_of_date_means_not_mean_daily_ratio():
    indices = np.array([[0, 1], [1, 0]])
    result = paired_statistic([.1, .9], [.2, 1.], indices, relative=True)
    assert result["estimate"] == pytest.approx(1 - .5 / .6)
    assert result["estimate"] != pytest.approx((.5 + .1) / 2)


def test_null_ic_retains_full_date_axis_and_counts_empty_replicates():
    frame = fixture(8)
    frame.loc[frame.model.isin(["pred_price", "pred_full"]), "rank_ic"] = np.nan
    dates = sorted(frame.date.unique())
    # Full and price overlap only on the last original date; they also each
    # have an unmatched observation on different earlier dates.
    frame.loc[frame.date.eq(dates[-1]) & frame.model.eq("pred_price"), "rank_ic"] = .2
    frame.loc[frame.date.eq(dates[-1]) & frame.model.eq("pred_full"), "rank_ic"] = .5
    frame.loc[frame.date.eq(dates[0]) & frame.model.eq("pred_price"), "rank_ic"] = .9
    frame.loc[frame.date.eq(dates[2]) & frame.model.eq("pred_full"), "rank_ic"] = -.8
    result = bootstrap(frame, block_lengths=(2,), replicates=120, seed=9)
    indices = circular_block_indices(8, 2, 120, 9)
    expected_empty = int((~(indices == 7).any(axis=1)).sum())
    assert expected_empty > 0
    for row in result["results"]:
        if row["metric"] == "full_minus_price_rank_ic":
            assert row["paired_finite_dates"] == 1
            assert row["empty_paired_replicates"] == expected_empty
            assert row["usable_replicates"] == 120 - expected_empty
            assert row["estimate"] == pytest.approx(.3)
            assert row["interval_2_5_percent"] == pytest.approx(.3)
    assert result["date_count"] == 8
    frame["rank_ic"] = np.nan
    result = bootstrap(frame, block_lengths=(2,), replicates=10)
    for row in result["results"]:
        if row["metric"] == "full_minus_price_rank_ic":
            assert row["estimate"] is row["interval_2_5_percent"] is None
            assert row["usable_replicates"] == 0
            assert row["empty_paired_replicates"] == 10


def test_blocks_keep_circular_adjacency_and_reject_oversized_lengths():
    indices = circular_block_indices(11, 4, 50, 3)
    assert indices.shape == (50, 11)
    for first, last in [(0, 4), (4, 8), (8, 11)]:
        assert (np.diff(indices[:, first:last], axis=1) % 11 == 1).all()
    with pytest.raises(ValueError, match="exceeds"):
        bootstrap(fixture(30))  # default block 60 cannot silently become 30


@pytest.mark.parametrize("mutation,match", [
    (lambda frame: frame.iloc[:-1], "Every date"),
    (lambda frame: pd.concat([frame, frame.head(1)]), "Duplicate"),
    (lambda frame: frame.assign(n=np.where(frame.model.eq("pred_full"), 999, frame.n)), "common evaluation denominator"),
    (lambda frame: frame.assign(universe_expansion_rate=np.where(frame.model.eq("pred_full"), .8, frame.universe_expansion_rate)), "event rates differ"),
])
def test_invalid_pairing_and_denominators_are_rejected(mutation, match):
    with pytest.raises(ValueError, match=match):
        prepare_metrics(mutation(fixture(5)))


def test_zero_mae_denominator_is_explicit_not_infinite():
    result = paired_statistic([0., 0.], [0., 0.], np.array([[0, 1], [1, 1]]), relative=True)
    assert result["estimate"] is None
    assert result["usable_replicates"] == 0
    assert result["empty_paired_replicates"] == 0
    assert result["zero_denominator_replicates"] == 2


def test_writer_serializes_nulls_and_leaves_no_partial_file(tmp_path):
    source = tmp_path / "comparison"
    source.mkdir()
    frame = fixture(8)
    frame["rank_ic"] = np.nan
    frame.to_csv(source / "common_metrics_by_date.csv", index=False)
    output = tmp_path / "intervals.json"
    result = run(source, output, block_lengths=(2,), replicates=10)
    assert json.loads(output.read_text()) == result
    assert len(result["source_sha256"]) == 64
    with pytest.raises(ValueError, match="exceeds"):
        run(source, tmp_path / "must_not_exist.json", block_lengths=(20,))
    assert not (tmp_path / "must_not_exist.json").exists()
