import numpy as np
import pandas as pd
import pytest

from factor_pipeline.price_volume_factors import build_price_volume_factors
from factor_pipeline.weekday import absolute_moves, build_weekday_factors, weekday_scores
from scripts.run_weekday_research import calendar_mix, confidence, fit_rank_models, top_hits


def prices(dates):
    # Two securities, one with Monday gaps, another with Friday gaps.
    close = pd.DataFrame(100., index=dates, columns=["a", "b"])
    move = np.where(dates.weekday.to_numpy()[:, None] == [0, 4], .02, .01)
    return {"open": close * np.exp(move), "adj_close": close,
            "volume": close * 1000.}


def test_same_weekday_shrinkage_by_hand():
    moves = np.array([[.02], [.01], [.02], [.01]])
    score, mean = weekday_scores(moves, [0, 1, 0, 1], lookback=4, minimum=4,
                                 min_per_day=2, shrink=2)
    assert np.isnan(score[:-1]).all()
    assert mean[-1, 0] == pytest.approx(.015)
    np.testing.assert_allclose(score[-1, 0, :2], [1/6, -1/6])
    assert np.isnan(score[-1, 0, 2:]).all()


def test_opt_in_panel_and_calendar_only_lookahead():
    calendar = pd.bdate_range(end="2025-01-06", periods=300)
    assert calendar[-3].weekday() == 3
    panel = prices(calendar[:-2])
    old = build_price_volume_factors(panel)
    new = build_price_volume_factors(panel, weekday_sessions=calendar)
    assert new.keys() - old.keys() == {
        "dow_gap_rel", "dow_post_entry_gap_rel", "dow_intraday_rel", "dow_abs_ret_rel"}
    for key in old:
        pd.testing.assert_frame_equal(old[key], new[key])
    assert new["dow_gap_rel"].iloc[-1, 1] > 0  # Friday open
    assert new["dow_post_entry_gap_rel"].iloc[-1, 0] > 0  # Monday after Friday entry
    assert new["dow_post_entry_gap_rel"].iloc[-1, 1] < 0
    assert new["dow_abs_ret_rel"].isna().all().all()  # zero denominator
    unknown = build_weekday_factors(panel, calendar[:-2])
    assert unknown["dow_post_entry_gap_rel"].tail(2).isna().all().all()


def test_holiday_and_future_prices_do_not_leak():
    # Monday closed. Thursday's first held gap ends on Tuesday, not Monday.
    dates = pd.bdate_range(end="2025-01-21", periods=300).drop(pd.Timestamp("2025-01-20"))
    panel = prices(dates)
    a = build_weekday_factors(panel, dates, batch_size=1)
    assert a["dow_post_entry_gap_rel"].iloc[-3, 0] < 0
    panel["open"].iloc[-2:] *= 11
    panel["adj_close"].iloc[-2:] *= .01
    b = build_weekday_factors(panel, dates, batch_size=2)
    for key in a:
        pd.testing.assert_frame_equal(a[key].iloc[:-2], b[key].iloc[:-2])


def test_missing_or_invalid_quote_is_not_carried_forward():
    m = absolute_moves([[10], [12], [14], [0]], [[10], [np.nan], [13], [14]])
    assert np.isfinite(m["gap"][1, 0])
    assert np.isnan(m["gap"][[0, 2, 3]]).all()
    assert np.isnan(m["day"][[1, 3]]).all()
    assert np.isnan(m["cc"][1:3]).all()


def test_bad_dates_and_panels_rejected():
    dates = pd.bdate_range("2024-06-03", periods=6)
    panel = prices(dates)
    for bad in [dates[::-1], dates.delete(2), dates.append(dates[-1:])]:
        with pytest.raises(ValueError):
            build_weekday_factors(panel, bad)
    with pytest.raises(ValueError):
        build_weekday_factors({**panel, "open": panel["open"].iloc[:, ::-1]}, dates)


def test_calendar_mix_neutral_week_and_special_closure():
    days = pd.bdate_range("2024-12-23", "2025-01-31").drop(pd.Timestamp("2025-01-09"))
    mix = calendar_mix(days, 10)
    np.testing.assert_array_equal(mix[days.get_loc("2024-12-27")], 0)
    assert mix[days.get_loc("2024-12-30"), 3] < 0
    np.testing.assert_array_equal(calendar_mix(days, 5)[0], 0)


def test_missing_top_pick_is_not_replaced():
    scores = np.arange(20)
    y = np.full(20, 2.)
    y[-1] = np.nan
    y[-2] = 1.
    assert top_hits(scores, y) == (2, 1, 0, 0)
    assert confidence(np.ones(30)) == (1, 1, 1)


def test_post_entry_labels_cannot_change_fit():
    days = pd.bdate_range(end="2025-01-08", periods=320).drop(pd.Timestamp("2025-01-01"))
    cuts = np.arange(len(days)+1) * 80
    a = np.random.default_rng(11).random((cuts[-1], 9))
    rows, _, fit, count = fit_rank_models(days, cuts, a, step=2)
    assert rows[0][:3] == [d.date() for d in pd.to_datetime(
        ["2024-12-30", "2024-12-31", "2025-01-02"])]
    a[cuts[days.get_loc("2024-12-31")-2]:, 0] *= -1
    _, _, refit, n = fit_rank_models(days, cuts, a, step=2)
    assert n == count
    for original, updated in zip(fit, refit):
        np.testing.assert_array_equal(original, updated)
