"""Reproduce the offline weekday study from saved Compustat and H5/H20 runs."""
from __future__ import annotations

import argparse
from contextlib import closing
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from factor_pipeline.weekday import absolute_moves, rolling_mean, validate_sessions, weekday_scores

# Signal-day inputs. The following research dates refer to *outcome* days for
# gap/one-day evaluations and decision days for the paired H5/H20 comparison.
FIT_END = pd.Timestamp("2024-12-30")
FIRST_TEST = pd.Timestamp("2025-01-02")
LAST_COMMON = pd.Timestamp("2026-10-29")
SEGMENTS = ("cc", "gap", "day")
HORIZONS = (5, 20)


def load_inputs(db, data, reports):
    """Require identical ex-ante rows for both horizons, even with missing labels."""
    db.read_parquet(str(data / "daily_bars.parquet")).create_view("source_bars")
    db.sql("""
        CREATE VIEW bars AS
        SELECT date::date AS dt, ticker AS security, adj_close AS cl, open AS op,
               raw_close AS px, market_cap AS cap, dollar_volume AS dv
        FROM source_bars
    """)
    dates = pd.DatetimeIndex(pd.read_csv(data / "dates.csv", parse_dates=["date"]).date)
    days = validate_sessions(dates)
    observed = db.sql("SELECT DISTINCT dt FROM bars ORDER BY dt").df().dt
    if not np.array_equal(days.values, observed.values):
        raise ValueError("Bar dates differ from the saved trading calendar")
    if (days[0] != pd.Timestamp("2019-01-02") or days[-1] != pd.Timestamp("2026-11-27")
            or len(days) != 1988 or FIRST_TEST not in days or LAST_COMMON not in days):
        raise ValueError("Expected the 2019–2026 Compustat research snapshot")
    securities = db.sql("SELECT DISTINCT security FROM bars ORDER BY 1").df().security
    if securities.isna().any():
        raise ValueError("Missing security in bars")
    db.register("sec_lookup", pd.DataFrame({"security": securities,
                                            "j": np.arange(len(securities), dtype=np.int32)}))
    db.register("day_lookup", pd.DataFrame({"dt": days, "t": np.arange(len(days), dtype=np.int32)}))
    predictions = {}
    for horizon in HORIZONS:
        src = reports / f"h{horizon}" / "walk_forward_predictions.csv"
        view = f"pred{horizon}"
        db.read_csv(str(src), dtype={"security": "VARCHAR"}).create_view(view)
        rows = db.sql(f"""
            SELECT t, j, log_expansion::DOUBLE AS y, pred_full::DOUBLE AS p
            FROM {view} a
            LEFT JOIN sec_lookup USING (security)
            LEFT JOIN day_lookup ON a.date::DATE = dt AND a.session = t
            ORDER BY t, j
        """).fetchnumpy()
        if any(np.ma.getmaskarray(rows[k]).any() for k in ("p", "j", "t")):
            raise ValueError("Missing prediction, unknown security or incorrect session")
        rows["y"] = np.ma.filled(rows["y"], np.nan)
        if not np.isfinite(rows["p"]).all():
            raise ValueError("Prediction contains nonfinite values")
        if ((np.diff(rows["t"]) == 0) & (np.diff(rows["j"]) == 0)).any():
            raise ValueError("Duplicate date/security prediction")
        if not np.array_equal(np.unique(rows["t"]), np.arange(252, len(days))):
            raise ValueError("Expected saved predictions from session 252 onward")
        predictions[horizon] = rows
    for k in ("t", "j"):
        if not np.array_equal(predictions[5][k], predictions[20][k]):
            raise ValueError("H5 and H20 have different signal rows")
    return days, len(securities), predictions


def calendar_mix(days, horizon):
    """Deviation from a balanced week. No prices or symbol-specific dates."""
    weights = np.zeros((len(days), 5))
    closure = pd.Timestamp("2025-01-09")
    for i, date in enumerate(days):
        upcoming = days[i+1:i+1+horizon]
        # Nasdaq announced the Carter closure on December 30, 2024.
        if date < pd.Timestamp("2024-12-30") and len(upcoming) and upcoming[-1] > closure:
            upcoming = upcoming.union(pd.DatetimeIndex([closure]))[:horizon]
        if len(upcoming) == horizon:
            weights[i] = np.bincount(upcoming.dayofweek, minlength=5) / horizon - 0.2
    return weights


def price_block(db, start, stop, ndates):
    rows = db.execute("""
        SELECT t, j, cl, op, px, cap, dv FROM bars
        JOIN sec_lookup USING (security) JOIN day_lookup USING (dt)
        WHERE j >= ? AND j < ?
    """, [start, stop]).fetchnumpy()
    width = stop - start
    if len(np.unique(rows["t"] * width + rows["j"])) != len(rows["t"]):
        raise ValueError("Duplicate date/security price")
    fields = {}
    for name in ("cl", "op", "px", "cap", "dv"):
        x = np.full((ndates, width), np.nan)
        x[rows["t"], rows["j"] - start] = np.ma.filled(rows[name].astype(float), np.nan)
        fields[name] = x
    return fields


def build_samples(db, days, nsec, t, j, batch_size):
    """Build features in bounded security batches. Only y uses future observations."""
    d = days.dayofweek.to_numpy()
    weights = {h: calendar_mix(days, h) for h in (1, *HORIZONS)}
    tilts = {h: np.zeros(len(t), np.float32) for h in weights}
    available = np.zeros(len(t), bool)
    # Columns: y, normal, matching, placebo; post also has controls and raw gap.
    one = {key: np.full((len(t), 4), np.nan, np.float32) for key in SEGMENTS}
    post = np.full((len(t), 9), np.nan, np.float32)
    order = np.argsort(j, kind="stable")
    edges = np.searchsorted(j[order], np.arange(0, nsec + batch_size, batch_size))
    for block, start in enumerate(range(0, nsec, batch_size)):
        end = min(nsec, start + batch_size)
        bars = price_block(db, start, end, len(days))
        pos = order[edges[block]:edges[block+1]]
        ti, ji = t[pos], j[pos] - start
        for segment, z in absolute_moves(bars["op"], bars["cl"]).items():
            cube, full = weekday_scores(z, d)
            w = cube[ti, ji]
            valid = np.isfinite(w).all(axis=1)
            if segment == "cc":
                available[pos] = valid
                centered = np.where(valid[:, None], w - w.mean(axis=1, keepdims=True), 0)
                for h, mix in weights.items():
                    tilts[h][pos] = (centered * mix[ti]).sum(axis=1)

            recent = rolling_mean(z, 20, 20)[0][ti, ji]
            for step in ((1, 2) if segment == "gap" else (1,)):
                valid_step = valid & (recent > 0) & (ti + step < len(days))
                i, k = ti[valid_step], ji[valid_step]
                u, idx = i + step, pos[valid_step]
                scale = recent[valid_step]
                matched = w[valid_step, d[u]]
                placebo = w[valid_step, (d[u] + 1) % 5]
                if step == 1:
                    one[segment][idx] = np.column_stack(
                        [z[u, k] / scale, full[i, k] / scale, matched, placebo])
                    continue

                # t+1 open entry. Gap exposure is t+1 close -> t+2 open.
                dv = bars["dv"]
                median = pd.DataFrame(dv).rolling(20, min_periods=20).median().to_numpy()
                liquid = ((bars["px"][i, k] >= 5) & (bars["cap"][i, k] >= 3e8)
                          & (rolling_mean(dv, 20, 20)[0][i, k] >= 5e6)
                          & (median[i, k] >= 1e6))
                post[idx] = np.column_stack([
                    z[u, k] / scale, full[i, k] / scale,
                    rolling_mean(z, 63, 55)[0][i, k] / scale,
                    rolling_mean(z, 5, 5)[0][i, k] / scale,
                    matched, placebo, liquid, z[u, k], scale])
            del cube
        if block % 6 == 0:
            print(f"Processed {end}/{nsec} securities", flush=True)
    return tilts, available, one, post


def zrank(a):
    ranks = pd.DataFrame(a).rank(method="average").to_numpy()
    sd = ranks.std(axis=0)
    if np.any(sd == 0):
        raise ValueError("Constant cross-section has no rank information")
    return (ranks - ranks.mean(axis=0)) / sd


def ic(predictions, target):
    return zrank(predictions).T @ zrank(target).ravel() / len(target)


def confidence(values, lag=20):
    x = np.asarray(values, float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return (np.nan,) * 3
    u = x - x.mean()
    variance = u @ u + 2 * sum(
        (1 - k / (lag + 1)) * (u[k:] @ u[:-k]) for k in range(1, min(lag+1, len(x))))
    half = 1.96 * np.sqrt(max(0, variance)) / len(x)
    return x.mean(), x.mean() - half, x.mean() + half


def top_hits(score, outcome):
    """Select first. A missing outcome is not a reason to promote another name."""
    n = int(np.ceil(0.1 * len(score)))
    top = outcome[np.argsort(-score, kind="stable")[:n]]
    valid = np.isfinite(top)
    hits = (top[valid] >= 1.5).sum()
    return n, valid.sum(), hits, hits / valid.sum() if valid.any() else np.nan


def fit_rank_models(days, cuts, samples, *, step, liquid=False, raw=False):
    """Fit date-equal rank regressions once, then freeze through the evaluation."""
    is_gap = step == 2
    n_controls = 1 if not is_gap else (4 if raw else 3)
    # Intercept, controls, same weekday, wrong weekday, target.
    size = n_controls + 4
    moments = np.zeros((size, size))
    base = list(range(n_controls + 1))
    columns = [base, base + [size-3], base + [size-2]]
    fitted = None
    results, fixed = [], []
    nfit = 0
    for i in range(252, len(days)-step):
        rows = samples[cuts[i]:cuts[i+1]].astype(float)
        feature_end = 6 if is_gap else 4
        eligible = np.isfinite(rows[:, 1:feature_end]).all(axis=1)
        if liquid:
            eligible &= rows[:, 6] == 1
        subset = rows[eligible]
        y = subset[:, 7 if raw else 0]
        observed = np.isfinite(y)
        if observed.sum() < 50:
            continue
        if raw:
            scale = subset[:, 8]
            features = np.column_stack([subset[:, 1:4]*scale[:, None], scale, subset[:, 4:6]])
        else:
            features = subset[:, 1:n_controls+3]
        x = np.column_stack([np.ones(len(y)), zrank(features)])
        date = days[i+step]
        if date <= FIT_END:
            z = np.column_stack([x[observed], zrank(y[observed])])
            moments += z.T @ z / len(z)
            nfit += 1
            continue
        if date < FIRST_TEST:
            continue
        if fitted is None:
            if days[i] < FIT_END or nfit == 0:
                raise ValueError("Training outcomes must be known by the first decision")
            fitted = [np.linalg.solve(moments[np.ix_(cols, cols)], moments[cols, -1])
                      for cols in columns]
        scores = np.column_stack([x[:, cols] @ b for cols, b in zip(columns, fitted)])
        if not is_gap:
            scores[:, 0] = features[:, 0]
        baseline, match, wrong = ic(scores[observed], y[observed])
        stats = [baseline, match, wrong, match - baseline, match - wrong]
        if not is_gap:
            results.append([date.date(), date.weekday(), (date-days[i]).days,
                            len(y), observed.sum(), *stats])
            normal, a, b = features[observed].T
            control, real, fake = ic(np.column_stack([normal, normal*(1+a), normal*(1+b)]),
                                     y[observed])
            fixed.append([date.date(), date.weekday(), observed.sum(), control, real, fake,
                          real-control, real-fake])
        elif raw:
            results.append([date.date(), observed.sum(), *stats])
        else:
            n, *before = top_hits(scores[:, 0], y)
            _, *after = top_hits(scores[:, 1], y)
            results.append([days[i].date(), days[i+1].date(), date.date(), date.weekday(),
                            len(y), observed.sum(), *stats, n, *before, *after])
    if not results:
        raise ValueError("No evaluable dates")
    return results, fixed, fitted, nfit


def rank_reports(days, cuts, one, post, out):
    metrics = ["base_ic", "matching_ic", "wrong_ic", "vs_base", "vs_wrong"]
    h1, fixed, fits, summaries = [], [], [], []
    for key, sample in one.items():
        rows, control, models, count = fit_rank_models(days, cuts, sample, step=1)
        h1.extend([row[0], row[1], row[2], key, *row[3:]] for row in rows)
        fixed.extend([row[0], row[1], key, *row[2:]] for row in control)
        for tag, coef in zip(("match", "wrong"), models[1:]):
            fits.append([key, tag, count, *coef])
    pd.DataFrame(fits, columns=["segment", "method", "fit_days", "intercept", "normal",
                                "weekday"]).to_csv(out / "calibration.csv", index=False)
    cal = pd.DataFrame(h1, columns=["session", "dow", "elapsed_days", "segment",
                                    "candidates", "n", *metrics])
    direct = pd.DataFrame(fixed, columns=["session", "dow", "segment", "n", *metrics])
    cal.to_csv(out / "calibrated_h1.csv", index=False)
    direct.to_csv(out / "daily_h1.csv", index=False)
    np.testing.assert_allclose(cal.base_ic, direct.base_ic, atol=1e-10, rtol=0)
    for method, sample in [("fixed", direct), ("calibrated", cal)]:
        for key, g in sample.groupby("segment"):
            summaries.append([method, key, len(g), g.n.sum(), g.base_ic.mean(),
                              g.matching_ic.mean(), g.wrong_ic.mean(),
                              *confidence(g.vs_base), *confidence(g.vs_wrong)])
    measures = ["N", "base_ic", "match_ic", "wrong_ic", "diff", "lo95", "hi95",
                "vs_wrong", "wlo95", "whi95"]
    pd.DataFrame(summaries, columns=["spec", "segment", "days", *measures]).to_csv(
        out / "h1_summary.csv", index=False)

    gap, raw, fits, summaries = [], [], [], []
    for universe in ("all", "liquid"):
        liquid = universe == "liquid"
        rows, _, models, count = fit_rank_models(days, cuts, post, step=2, liquid=liquid)
        alternative, _, _, _ = fit_rank_models(days, cuts, post, step=2, liquid=liquid, raw=True)
        gap.extend([universe, *row] for row in rows)
        raw.extend([universe, *row] for row in alternative)
        for tag, coef in zip(("base", "match", "placebo"), models):
            fits.append([universe, tag, count, *coef])
    pd.DataFrame(fits, columns=["universe", "model", "nfit", "intercept", "ratio252",
                                "ratio63", "ratio5", "weekday"]).to_csv(
        out / "post_entry_coefficients.csv", index=False)
    metrics = ["base_ic", "match_ic", "wrong_ic", "vs_base", "vs_wrong"]
    pd.DataFrame(raw, columns=["universe", "target", "n_labels", *metrics]).to_csv(
        out / "post_entry_rawgap.csv", index=False)
    panel = pd.DataFrame(gap, columns=[
        "universe", "decision", "entry", "target", "dow", "n_signals", "n_labels",
        *metrics, "top_n", "base_valid", "base_hits", "base_hit_rate", "day_valid",
        "day_hits", "day_hit_rate"])
    panel.to_csv(out / "post_entry_gap.csv", index=False)
    for name, g in panel.groupby("universe"):
        summaries.append([name, len(g), g.n_signals.sum(), g.n_labels.sum(),
                          g.base_ic.mean(), g.match_ic.mean(), g.wrong_ic.mean(),
                          *confidence(g.vs_base), *confidence(g.vs_wrong),
                          g.base_hit_rate.mean(), g.day_hit_rate.mean(),
                          *confidence(g.day_hit_rate - g.base_hit_rate)])
    summary = pd.DataFrame(summaries, columns=["universe", "days", "signals", *measures,
                                              "base_rate", "weekday_rate", "rate_diff",
                                              "rate_lo95", "rate_hi95"])
    summary.to_csv(out / "post_entry_summary.csv", index=False)
    print(summary.to_string(index=False))


def overlay_metrics(score, y):
    top = np.argsort(-score, kind="stable")[:int(np.ceil(0.1 * len(score)))]
    return np.array([ic(score, y)[0], np.abs(score-y).mean(), (y[top] >= np.log(1.5)).mean()])


def overlay_reports(days, cuts, predictions, tilts, available, out, reports):
    """Estimate a one-coefficient correction on matured forecast errors only."""
    common = np.isfinite(predictions[5]["y"]) & np.isfinite(predictions[20]["y"])
    test = np.flatnonzero((days >= FIRST_TEST) & (days <= LAST_COMMON))
    frames, summaries = [], []
    for h in HORIZONS:
        y, p = predictions[h]["y"], predictions[h]["p"]
        for method, key in [("next", 1), ("mix", h)]:
            x = tilts[key].astype(float)
            cov, var = np.zeros(len(days)), np.zeros(len(days))
            for i in range(252, len(days)):
                sl = slice(cuts[i], cuts[i+1])
                obs = available[sl]
                if obs.any():
                    x[sl][obs] -= x[sl][obs].mean()
                use = np.isfinite(y[sl]) & obs
                if use.sum() > 1:
                    v = x[sl][use]
                    v -= v.mean()
                    cov[i] = v @ (y[sl][use] - p[sl][use])
                    var[i] = v @ v
            records = []
            for i in test:
                # Refit every 21 sessions. Training outcome date < refit date.
                cutoff = 252 + (i-252)//21*21 - h
                denom = var[:cutoff].sum()
                beta = cov[:cutoff].sum() / denom if denom > 0 else 0.0
                sl = slice(cuts[i], cuts[i+1])
                q = common[sl]
                y0, p0, x0 = y[sl][q], p[sl][q], x[sl][q]
                before = overlay_metrics(p0, y0)
                after = overlay_metrics(p0 + beta*x0, y0)
                records.append([days[i].date(), h, method, len(y0), available[sl][q].mean(),
                                beta, int(np.ptp(x0) > 0), *before, *after, *(after-before)])
            df = pd.DataFrame(records, columns=[
                "date", "H", "method", "n", "coverage", "beta", "active",
                "ic0", "mae0", "top0", "ic1", "mae1", "top1", "d_ic", "d_mae", "d_top"])
            frames.append(df)
            for metric in ("ic", "mae", "top"):
                summaries.append([h, method, metric, len(df), df.n.sum(), df.coverage.mean(),
                                  df.active.sum(), df[metric+"0"].mean(), df[metric+"1"].mean(),
                                  *confidence(df["d_"+metric])])
    combined = pd.concat(frames)
    benchmark = pd.read_csv(reports / "comparison/common_metrics_summary.csv")
    for h in HORIZONS:
        b = benchmark[(benchmark.model == "pred_full") & (benchmark.horizon == h)].iloc[0]
        part = combined[(combined.H == h) & (combined.method == "mix")]
        if len(part) != b.n_dates or part.n.sum() != b.evaluated_rows:
            raise ValueError("Mismatch with the original paired sample")
        np.testing.assert_allclose(part[["ic0", "mae0", "top0"]].mean(),
                                   [b.rank_ic, b.log_mae, b.top_decile_expansion_rate],
                                   atol=1e-10, rtol=0)
    combined.to_csv(out / "overlay_by_date.csv", index=False)
    pd.DataFrame(summaries, columns=["H", "method", "metric", "days", "N", "coverage",
                                     "active", "base", "plus", "diff", "lo95", "hi95"]).to_csv(
        out / "overlay_summary.csv", index=False)


def run(source_root, output_dir, batch_size=400):
    import duckdb

    data = source_root / "data/processed_wrds_2019_2026"
    reports = source_root / "reports/volatility_2025_2026"
    if batch_size < 1:
        raise ValueError("Batch size must be positive")
    out = output_dir.resolve()
    if any(out.is_relative_to(path.resolve()) for path in (source_root/"data", reports, ROOT/"data")):
        raise ValueError("Choose an output directory separate from research inputs")
    with tempfile.TemporaryDirectory() as work, closing(duckdb.connect(config={
        "threads": 3, "memory_limit": "650MB", "temp_directory": work,
    })) as db:
        days, nsec, forecasts = load_inputs(db, data, reports)
        t, j = forecasts[5]["t"], forecasts[5]["j"]
        cuts = np.searchsorted(t, np.arange(len(days)+1))
        tilts, available, one, post = build_samples(db, days, nsec, t, j, batch_size)
    out.mkdir(parents=True, exist_ok=True)
    overlay_reports(days, cuts, forecasts, tilts, available, out, reports)
    rank_reports(days, cuts, one, post, out)
    manifest = dict(source="compustat_wrds", first_session=str(days[0].date()),
                    last_session=str(days[-1].date()), fit_through=str(FIT_END.date()),
                    evaluation_start=str(FIRST_TEST.date()), last_overlay_decision=str(LAST_COMMON.date()),
                    eligible_rows=len(t), first_held_gap="t+1 close to t+2 open",
                    lookback=252, min_observed=210, min_weekday=35, shrink=50, hac_lags=20,
                    scope="Exploratory ranking, no order simulation or option profitability")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=ROOT)
    parser.add_argument("--output-dir", type=Path, default=ROOT/"reports/weekday")
    parser.add_argument("--batch-size", type=int, default=400)
    run(**vars(parser.parse_args()))
