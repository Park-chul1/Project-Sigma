"""Daily, security-specific weekday effects. Only observation times <= t enter a score.

The market calendar, including any known future sessions, must be supplied by the
caller. A missing price never shortens the time axis or turns into a zero return.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def rolling_mean(values: np.ndarray, window: int, minimum: int):
    """Rolling mean and count over market rows, ignoring missing observations."""
    def sums(array):
        accum = np.empty((len(array) + 1, array.shape[1]), dtype=float)
        accum[0] = 0
        np.cumsum(array, axis=0, out=accum[1:])
        starts = np.maximum(0, np.arange(1, len(array) + 1) - window)
        return accum[1:] - accum[starts]

    valid = np.isfinite(values)
    counts = sums(valid)
    total = sums(np.where(valid, values, 0.0))
    return np.divide(total, counts, out=np.full_like(total, np.nan),
                     where=counts >= minimum), counts


def absolute_moves(open_prices, close_prices):
    """Use split-consistent prices. Gap, intraday, and close-to-close log magnitudes."""
    def log_price(prices):
        x = np.asarray(prices, dtype=float)
        return np.log(x, out=np.full_like(x, np.nan), where=(x > 0) & np.isfinite(x))

    opening, closing = log_price(open_prices), log_price(close_prices)
    prior = np.full_like(closing, np.nan)
    prior[1:] = closing[:-1]
    return {"gap": np.abs(opening - prior), "day": np.abs(closing - opening),
            "cc": np.abs(closing - prior)}


def weekday_scores(moves, weekdays, *, lookback=252, minimum=210,
                   min_per_day=35, shrink=50.0):
    """Return a [session, security, Mon..Fri] score tensor and trailing mean."""
    moves = np.asarray(moves, dtype=float)
    weekdays = np.asarray(weekdays)
    if moves.ndim != 2 or weekdays.shape != (len(moves),):
        raise ValueError("Expected T x N moves and T weekday numbers")
    if not np.isin(weekdays, np.arange(5)).all():
        raise ValueError("Expected Monday through Friday trading sessions")
    if not (0 < minimum <= lookback and 0 < min_per_day <= lookback
            and np.isfinite(shrink) and shrink >= 0):
        raise ValueError("Invalid weekday history or shrinkage")
    average, _ = rolling_mean(moves, lookback, minimum)
    denominator = np.where(average > 0, average, np.nan)
    scores = np.empty((*moves.shape, 5))
    for k in range(5):
        matching = np.where(weekdays[:, None] == k, moves, np.nan)
        mean, n = rolling_mean(matching, lookback, min_per_day)
        weight = np.divide(n, n + shrink, out=np.zeros_like(n), where=n > 0)
        scores[:, :, k] = weight * (mean / denominator - 1)
    return scores, average


def validate_sessions(sessions):
    dates = pd.DatetimeIndex(sessions)
    if (dates.empty or dates.hasnans or not dates.is_monotonic_increasing
            or not dates.is_unique or not dates.equals(dates.normalize())
            or (dates.dayofweek > 4).any()):
        raise ValueError("Expected unique ordered weekday session dates at midnight")
    return dates


def build_weekday_factors(panel, sessions, *, batch_size=256):
    """Return research exposures at close t, aligned to the original panel.

    sessions must cover each historical row, with optional scheduled dates at
    the end. Missing future calendar rows yield missing exposures, never a
    guessed Monday. Inputs need no future prices. Use a vintage calendar for
    historical decisions affected by exceptional exchange closures.
    """
    opening, closing = panel["open"], panel["adj_close"]
    dates = validate_sessions(sessions)
    if (not opening.index.equals(closing.index)
            or not opening.columns.equals(closing.columns)
            or closing.columns.has_duplicates or batch_size < 1):
        raise ValueError("Price panels must be aligned and have unique securities")
    if not closing.index.equals(dates[:len(closing)]):
        raise ValueError("Calendar must start at the first bar and cover every historical row")

    schedule = {"gap": [("dow_gap_rel", 1), ("dow_post_entry_gap_rel", 2)],
                "day": [("dow_intraday_rel", 1)], "cc": [("dow_abs_ret_rel", 1)]}
    result = {name: np.full(closing.shape, np.nan)
              for fields in schedule.values() for name, _ in fields}
    d = dates.dayofweek.to_numpy()
    for start in range(0, closing.shape[1], batch_size):
        cols = slice(start, start + batch_size)
        moves = absolute_moves(opening.iloc[:, cols], closing.iloc[:, cols])
        for segment, values in moves.items():
            scores, _ = weekday_scores(values, d[:len(closing)])
            # Like the research sample, require adequate history for all weekdays.
            scores[~np.isfinite(scores).all(axis=2)] = np.nan
            for name, offset in schedule[segment]:
                i = np.arange(max(0, min(len(closing), len(dates) - offset)))
                result[name][i, cols] = scores[i, :, d[i + offset]]
    return {name: pd.DataFrame(a, index=closing.index, columns=closing.columns)
            for name, a in result.items()}
