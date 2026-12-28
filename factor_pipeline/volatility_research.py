"""Research-only forward-volatility regression; no broker or option execution.

Features at close t predict returns ending t+1,...,t+h. Predictions are
conditional geometric levels (log-space regression), not expected option P&L.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def volatility_targets(close: pd.DataFrame, horizon: int = 5, lookback: int = 20):
    """Annualized RMS log returns; require complete windows, never fill prices."""
    if horizon < 1 or lookback < 2:
        raise ValueError("horizon >= 1 and lookback >= 2 required")
    if not close.index.is_monotonic_increasing or close.index.has_duplicates:
        raise ValueError("Dates must be unique and increasing on a trading-session grid")
    prices = close.where(np.isfinite(close) & close.gt(0))
    squared = np.log(prices).diff().pow(2)
    past = np.sqrt(252 * squared.rolling(lookback, min_periods=lookback).mean())
    future = np.sqrt(252 * squared.rolling(horizon, min_periods=horizon).mean().shift(-horizon))
    # A fixed 1% annualized floor avoids unstable ratios for nearly stale prices.
    ratio = future.clip(lower=.01) / past.clip(lower=.01)
    return {"rv_past": past, "rv_future": future,
            "log_expansion": np.log(ratio), "expansion_ratio": ratio}


def make_samples(factors: dict[str, pd.DataFrame], close: pd.DataFrame,
                 eligible: pd.DataFrame, horizon: int = 5, lookback: int = 20,
                 label_batch_size: int | None = None):
    """Keep unlabeled eligible rows for live research scoring and coverage audit."""
    if label_batch_size is not None and (not isinstance(label_batch_size, int) or label_batch_size < 1):
        raise ValueError("label_batch_size must be a positive integer")
    mask = eligible.reindex_like(close).fillna(False).to_numpy(dtype=bool)
    ti, ni = np.where(mask)
    frame = pd.DataFrame({"date": close.index.to_numpy()[ti],
                          "security": close.columns.to_numpy()[ni], "session": ti})
    ends = np.full(len(ti), np.datetime64("NaT"), dtype="datetime64[ns]")
    known = ti + horizon < len(close)
    ends[known] = close.index.to_numpy()[ti[known] + horizon]
    frame["label_end"] = ends
    if label_batch_size is None:
        labels = volatility_targets(close, horizon, lookback)
        for name, values in labels.items():
            selected = values.to_numpy()[ti, ni]
            selected[~np.isfinite(selected)] = np.nan
            frame[name] = selected
        market = labels["rv_past"].where(eligible).median(axis=1)
    else:
        # All rolling operations are security-local; retain only the one dense
        # past-volatility panel needed for the exact cross-sectional median.
        selected_labels = {name: np.full(len(ti), np.nan)
                           for name in ("rv_past", "rv_future", "log_expansion", "expansion_ratio")}
        market_past = np.full(close.shape, np.nan)
        for start in range(0, close.shape[1], label_batch_size):
            stop = min(start + label_batch_size, close.shape[1])
            labels = volatility_targets(close.iloc[:, start:stop], horizon, lookback)
            positions = np.flatnonzero((ni >= start) & (ni < stop))
            rows, columns = ti[positions], ni[positions] - start
            for name, values in labels.items():
                selected = values.to_numpy()[rows, columns]
                selected[~np.isfinite(selected)] = np.nan
                selected_labels[name][positions] = selected
            market_past[:, start:stop] = labels["rv_past"].where(mask[:, start:stop]).to_numpy()
            del labels, positions, rows, columns
        market = pd.DataFrame(market_past, index=close.index, columns=close.columns).median(axis=1)
        del market_past
        for name in list(selected_labels):
            frame[name] = selected_labels.pop(name)
    features = []
    for name, values in factors.items():
        key = "x__" + name
        aligned = values if values.index.equals(close.index) and values.columns.equals(close.columns) else values.reindex_like(close)
        selected = aligned.to_numpy()[ti, ni].astype(float, copy=False)
        selected[~np.isfinite(selected)] = np.nan
        frame[key] = selected
        features.append(key)
    frame["x__log_rv_past"] = np.log(frame.rv_past.clip(lower=.01))
    features.append("x__log_rv_past")
    # Retain an absolute market-state feature; cross-sectional z-scores erase it.
    frame["x__market_median_rv"] = frame.date.map(market)
    features.append("x__market_median_rv")
    return frame, features


class LogExpansionRidge:
    """Training-only coverage, clipping, imputation and scaling; fixed L2 penalty."""

    def __init__(self, alpha: float = .01, min_coverage: float = .5):
        if alpha <= 0 or not 0 < min_coverage <= 1:
            raise ValueError("alpha > 0 and 0 < min_coverage <= 1 required")
        self.alpha, self.min_coverage = alpha, min_coverage

    def fit(self, train: pd.DataFrame, features: list[str], batch_size: int = 25000):
        if not features or any(not c.startswith("x__") for c in features):
            raise ValueError("Use only explicitly named x__ features, never outcomes")
        if not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        valid = np.isfinite(train.log_expansion)
        if not valid.all():
            train = train.loc[valid]
        if len(train) < 10:
            raise ValueError("Insufficient matured training labels")
        if len(train) > batch_size:
            return self._fit_batched(train, features, batch_size)
        x = train[features].replace([np.inf, -np.inf], np.nan)
        self.features = x.columns[x.notna().mean().ge(self.min_coverage)].tolist()
        if not self.features:
            raise ValueError("No features meet training coverage")
        x = x[self.features]
        self.lo, self.hi = x.quantile(.01), x.quantile(.99)
        x = x.clip(self.lo, self.hi, axis=1)
        self.median = x.median()
        filled = x.fillna(self.median)
        self.mean = filled.mean()
        self.scale = filled.std(ddof=0).where(lambda v: v > 1e-12, 1.)
        del x, filled
        z = self.transform(train)
        self.center = z.mean(axis=0)
        self.intercept = float(train.log_expansion.mean())
        y = train.log_expansion.to_numpy() - self.intercept
        n, width = z.shape
        z -= self.center
        a = np.empty((n + width, width), dtype=float)
        a[:n] = z
        a[n:] = np.sqrt(n * self.alpha) * np.eye(width)
        del z
        b = np.r_[y, np.zeros(width)]
        self.coef = np.linalg.lstsq(a, b, rcond=None)[0]
        return self

    def _fit_batched(self, train, features, batch_size):
        """Same float64 augmented least squares via bounded block QR.

        Exact quantiles/medians use each entire training column. Only the
        transformed design is split into row blocks. QR retains the original
        least-squares objective without forming normal equations or a huge
        augmented matrix; the final small problem still uses lstsq.
        """
        stats = {}
        for name in features:
            values = train[name].replace([np.inf, -np.inf], np.nan)
            if values.notna().mean() < self.min_coverage:
                continue
            lo, hi = values.quantile(.01), values.quantile(.99)
            clipped = values.clip(lo, hi)
            median = clipped.median()
            filled = clipped.fillna(median)
            scale = filled.std(ddof=0)
            stats[name] = (lo, hi, median, filled.mean(), scale if scale > 1e-12 else 1.)
        if not stats:
            raise ValueError("No features meet training coverage")
        self.features = list(stats)
        parameters = pd.DataFrame(stats, index=["lo", "hi", "median", "mean", "scale"])
        self.lo, self.hi, self.median, self.mean, self.scale = [
            parameters.loc[name].rename(None) for name in parameters.index]
        del values, clipped, filled, parameters, stats
        n, width = len(train), 2 * len(self.features)
        total = np.zeros(width)
        for start in range(0, n, batch_size):
            z = self.transform(train.iloc[start:start + batch_size])
            total += z.sum(axis=0)
        self.center = total / n
        self.intercept = float(train.log_expansion.mean())
        r, rhs = np.empty((0, width)), np.empty(0)
        for start in range(0, n, batch_size):
            block = train.iloc[start:start + batch_size]
            z = self.transform(block)
            z -= self.center
            y = block.log_expansion.to_numpy() - self.intercept
            q, block_r = np.linalg.qr(z, mode="reduced")
            block_rhs = q.T @ y
            del z, q, block
            q, r = np.linalg.qr(np.vstack([r, block_r]), mode="reduced")
            rhs = q.T @ np.r_[rhs, block_rhs]
        a = np.vstack([r, np.sqrt(n * self.alpha) * np.eye(width)])
        b = np.r_[rhs, np.zeros(width)]
        self.coef = np.linalg.lstsq(a, b, rcond=None)[0]
        return self

    def transform(self, frame: pd.DataFrame):
        x = frame[self.features].to_numpy(dtype=float, copy=True)
        missing = ~np.isfinite(x)
        x[missing] = np.nan
        np.clip(x, self.lo.to_numpy(), self.hi.to_numpy(), out=x)
        np.copyto(x, np.broadcast_to(self.median.to_numpy(), x.shape), where=missing)
        x -= self.mean.to_numpy()
        x /= self.scale.to_numpy()
        result = np.empty((len(x), 2 * x.shape[1]), dtype=float)
        result[:, :x.shape[1]] = x
        result[:, x.shape[1]:] = missing
        return result

    def predict(self, frame: pd.DataFrame):
        return self.intercept + (self.transform(frame) - self.center) @ self.coef


def matured_history(samples: pd.DataFrame, cutoff, horizon: int):
    """Strictly earlier label endpoints; fixed h-session sampling reduces overlap."""
    # Boolean selection already owns its rows; a second .copy() would briefly
    # duplicate the entire (potentially million-row) training feature table.
    return samples.loc[
        samples.label_end.lt(pd.Timestamp(cutoff))
        & samples.session.mod(horizon).eq(0)
        & np.isfinite(samples.log_expansion)
    ]


def walk_forward(samples, feature_sets, horizon=5, min_train_sessions=252,
                 test_sessions=21, alpha=.01, min_coverage=.5,
                 retain_features=True, progress=None):
    """Expanding training windows; refit at each test block, purge immature labels."""
    if horizon < 1 or min_train_sessions < 1 or test_sessions < 1:
        raise ValueError("Session counts must be positive")
    sessions = samples[["session", "date"]].drop_duplicates().sort_values("session")
    outputs = []
    for start in range(min_train_sessions, int(samples.session.max()) + 1, test_sessions):
        block = sessions.loc[sessions.session.ge(start) & sessions.session.lt(start + test_sessions)]
        if block.empty:
            continue
        cutoff = block.date.iloc[0]
        train = matured_history(samples, cutoff, horizon)
        # Predict every daily close. Only the training library is thinned.
        test = samples.loc[samples.session.isin(block.session)].copy()
        if len(train) < 10 or test.empty:
            continue
        if progress:
            progress(f"fit {cutoff.date()}: {len(train):,} training rows, {len(test):,} predictions")
        test["fit_cutoff"] = cutoff
        test["max_training_label_end"] = train.label_end.max()
        test["pred_persistence"] = 0.
        for name, features in feature_sets.items():
            model = LogExpansionRidge(alpha, min_coverage).fit(train, features)
            test["pred_" + name] = model.predict(test)
            del model
        outputs.append(test if retain_features else test.drop(columns=[c for c in test if c.startswith("x__")]))
        del train, test
    if not outputs:
        raise ValueError("Not enough sessions for walk-forward evaluation")
    return pd.concat(outputs, ignore_index=True)


def evaluate(predictions: pd.DataFrame, expansion_threshold=1.5):
    """Macro-average daily metrics; incomplete labels remain in separate audit."""
    rows = []
    for date, group in predictions.groupby("date"):
        valid = group.loc[np.isfinite(group.log_expansion)]
        if len(valid) < 2:
            continue
        for name in [c for c in group if c.startswith("pred_")]:
            g = valid.loc[np.isfinite(valid[name])]
            if len(g) < 2:
                continue
            y, p = g.log_expansion, g[name]
            tied = p.nunique() < 2
            top = g.nlargest(max(1, int(np.ceil(.1 * len(g)))), name)
            rows.append({"date": date, "model": name, "n": len(g),
                         "log_mae": float((p-y).abs().mean()),
                         "rank_ic": np.nan if tied or y.nunique() < 2 else float(p.rank().corr(y.rank())),
                         "top_decile_expansion_rate": np.nan if tied else float(top.expansion_ratio.ge(expansion_threshold).mean()),
                         "universe_expansion_rate": float(g.expansion_ratio.ge(expansion_threshold).mean())})
    return pd.DataFrame(rows)


def similar_history(model, history, query, horizon=5, k=30, batch_size=25000):
    """Search ALL historical outcomes, excluding the query's own security.

    Output frequency is descriptive, not a calibrated probability. Return raw
    neighbors so same-date/sector concentration can be audited before trading.
    """
    if k < 1 or horizon < 1 or len(query) != 1 or batch_size < 1:
        raise ValueError("One query, k >= 1, horizon >= 1 and batch_size >= 1 required")
    q = query.iloc[0]
    positions = np.flatnonzero((history.label_end.lt(q.date)
                       & history.security.ne(q.security)
                       & history.session.mod(horizon).eq(0)
                       & np.isfinite(history.log_expansion)).to_numpy())
    if not len(positions):
        return history.iloc[:0].assign(distance=pd.Series(dtype=float))
    zq = model.transform(query)[0]
    distance = np.empty(len(positions), dtype=float)
    for start in range(0, len(positions), batch_size):
        stop = min(start + batch_size, len(positions))
        z = model.transform(history.iloc[positions[start:stop]])
        z -= zq
        np.square(z, out=z)
        distance[start:stop] = np.sqrt(z.mean(axis=1))
    # Take at most one observation per security; no repeated adjacent episodes.
    ranked = pd.DataFrame({"position": positions, "security": history.security.iloc[positions].to_numpy(),
                           "distance": distance})
    selected = ranked.sort_values("distance", kind="stable").drop_duplicates("security").head(k)
    result = history.iloc[selected.position.to_numpy()].copy()
    result["distance"] = selected.distance.to_numpy()
    return result
