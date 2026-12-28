import unittest
import numpy as np
import pandas as pd
import tempfile
import json
from pathlib import Path

from factor_pipeline.volatility_research import (
    volatility_targets, make_samples, matured_history, LogExpansionRidge,
    walk_forward, similar_history,
)


class VolatilityResearchTests(unittest.TestCase):
    def fixture(self):
        rng = np.random.default_rng(8)
        dates = pd.bdate_range("2020-01-01", periods=180)
        returns = rng.normal(0, .015, (180, 12))
        close = pd.DataFrame(100*np.exp(returns.cumsum(axis=0)), index=dates,
                             columns=[str(i) for i in range(12)])
        factors = {"momentum": close/close.shift(5)-1, "size": close}
        return make_samples(factors, close, close.gt(0), 5)

    def test_forward_window_and_tail(self):
        r = np.arange(1, 31)/1000
        close = pd.DataFrame({"A": 100*np.exp(np.r_[0, r].cumsum())},
                             index=pd.bdate_range("2020-01-01", periods=31))
        result = volatility_targets(close, 5)
        self.assertAlmostEqual(result["rv_future"].iloc[20, 0], np.sqrt(252*np.mean(r[20:25]**2)))
        self.assertTrue(result["rv_future"].tail(5).isna().all().all())
        close.iloc[23, 0] = np.nan
        self.assertTrue(np.isnan(volatility_targets(close, 5)["rv_future"].iloc[20, 0]))

    def test_future_price_change_does_not_change_past_features(self):
        close = pd.DataFrame({"A": np.exp(np.arange(50)*.01)}, index=pd.bdate_range("2020-01-01", periods=50))
        before = volatility_targets(close, 5)
        close.iloc[35:] *= 5
        after = volatility_targets(close, 5)
        pd.testing.assert_frame_equal(before["rv_past"].iloc[:35], after["rv_past"].iloc[:35])
        self.assertNotEqual(before["rv_future"].iloc[32, 0], after["rv_future"].iloc[32, 0])

    def test_purge_and_unlabeled_latest(self):
        samples, features = self.fixture()
        result = walk_forward(samples, {"full": features}, min_train_sessions=70, test_sessions=20)
        self.assertTrue((result.max_training_label_end < result.fit_cutoff).all())
        self.assertEqual(result.date.nunique(), 110)
        self.assertEqual(len(result), 110 * 12)
        self.assertTrue(samples.loc[samples.session.eq(179), "log_expansion"].isna().all())

    def test_training_only_preprocessing_and_target_guard(self):
        samples, features = self.fixture()
        train = matured_history(samples, samples.date.max(), 5)
        model = LogExpansionRidge().fit(train, features)
        median = model.median.copy()
        query = samples.tail(1).copy()
        query[features[0]] = 1e20
        self.assertTrue(np.isfinite(model.predict(query)).all())
        pd.testing.assert_series_equal(median, model.median)
        with self.assertRaises(ValueError):
            LogExpansionRidge().fit(train, features + ["rv_future"])

    def test_block_qr_matches_dense_ridge_with_missing_and_constant_features(self):
        samples, features = self.fixture()
        samples.loc[samples.index[::13], features[0]] = np.nan
        samples.loc[samples.index[::17], features[1]] = np.inf
        samples["x__constant"] = 4.
        samples["x__sparse"] = np.nan
        features += ["x__constant", "x__sparse"]
        train = matured_history(samples, samples.date.max(), 5)
        dense = LogExpansionRidge().fit(train, features, batch_size=len(train))
        for batch_size in (7, 29, 100):
            with self.subTest(batch_size=batch_size):
                batched = LogExpansionRidge().fit(train, features, batch_size=batch_size)
                self.assertEqual(batched.features, dense.features)
                for name in ("lo", "hi", "median", "mean", "scale", "center", "coef"):
                    np.testing.assert_allclose(getattr(batched, name), getattr(dense, name),
                                               rtol=1e-12, atol=1e-12)
                np.testing.assert_allclose(batched.predict(samples), dense.predict(samples),
                                           rtol=1e-12, atol=1e-12)

    def test_batched_labels_preserve_global_market_median_and_sample_order(self):
        rng = np.random.default_rng(17)
        dates = pd.bdate_range("2020-01-01", periods=75)
        close = pd.DataFrame(np.exp(rng.normal(0, .02, (75, 9)).cumsum(axis=0)),
                             index=dates, columns=list("IFADHEBCG"))
        close.iloc[30:40, 2] = np.nan
        close.iloc[15, 0] = 0.
        eligible = close.gt(0) & pd.DataFrame(rng.uniform(size=close.shape) > .2,
                                             index=dates, columns=close.columns)
        factors = {"momentum": close / close.shift(5) - 1}
        for horizon in (5, 20):
            expected, features = make_samples(factors, close, eligible, horizon)
            for batch_size in (1, 4, 20):
                with self.subTest(horizon=horizon, batch_size=batch_size):
                    actual, actual_features = make_samples(
                        factors, close, eligible, horizon, label_batch_size=batch_size)
                    self.assertEqual(actual_features, features)
                    pd.testing.assert_frame_equal(actual, expected, check_exact=True)

    def test_streamed_panel_reader_matches_pivot_and_validates_across_batches(self):
        from factor_pipeline.panel import bars_long_to_panel
        from scripts.run_volatility_research import _read_price_panels
        dates = pd.bdate_range("2024-01-02", periods=4)
        ids = ["B", "A", "C"]
        bars = pd.DataFrame({"date": np.repeat(dates, 3), "ticker": ids * 4,
                             "source": "compustat_wrds"})
        fields = ("open", "high", "low", "adj_close", "volume", "raw_close", "market_cap")
        for field in fields:
            bars[field] = np.arange(len(bars), dtype=float) + 1
        bars.loc[2, "high"] = np.nan
        bars = bars.drop(index=4).sample(frac=1, random_state=3)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bars.parquet"
            bars.to_parquet(path, index=False, row_group_size=2)
            expected = bars_long_to_panel(bars, ids)
            actual = _read_price_panels(path, dates, ids, batch_size=3)
            for field in fields:
                pd.testing.assert_frame_equal(actual[field], expected[field], check_exact=True)
            # The repeated row lies in another record batch/row group.
            pd.concat([bars, bars.iloc[:1]]).to_parquet(path, index=False, row_group_size=2)
            with self.assertRaisesRegex(ValueError, "Duplicate security/date bars"):
                _read_price_panels(path, dates, ids, batch_size=3)
            bars.to_parquet(path, index=False)
            with self.assertRaisesRegex(ValueError, "dates.csv and daily bars disagree"):
                _read_price_panels(path, dates[:-1], ids, batch_size=3)
            bars.loc[bars.index[-1], "source"] = "other_source"
            bars.to_parquet(path, index=False, row_group_size=2)
            with self.assertRaisesRegex(ValueError, "exclusively from Compustat/WRDS"):
                _read_price_panels(path, dates, ids, batch_size=3)

    def test_neighbors_mature_diverse_and_not_positive_only(self):
        samples, features = self.fixture()
        query = samples.tail(1)
        train = matured_history(samples, query.date.iloc[0], 5)
        train["log_expansion"] = -1.
        train["expansion_ratio"] = np.exp(-1.)
        model = LogExpansionRidge().fit(train, features)
        hits = similar_history(model, samples.assign(log_expansion=-1., expansion_ratio=np.exp(-1.)), query, k=30)
        self.assertGreater(len(hits), 0)
        self.assertTrue((hits.label_end < query.date.iloc[0]).all())
        self.assertFalse(hits.security.eq(query.security.iloc[0]).any())
        self.assertEqual(hits.security.nunique(), len(hits))
        self.assertTrue(hits.expansion_ratio.lt(1).all())

    def test_compact_predictions_preserve_all_forecasts_and_purge(self):
        samples, features = self.fixture()
        kwargs = dict(min_train_sessions=70, test_sessions=20)
        full = walk_forward(samples, {"full": features}, **kwargs)
        messages = []
        compact = walk_forward(samples, {"full": features}, retain_features=False,
                               progress=messages.append, **kwargs)
        pd.testing.assert_frame_equal(compact, full.drop(columns=features))
        self.assertEqual(len(messages), 6)

    def test_batched_neighbors_match_brute_force_with_missing_values(self):
        samples, features = self.fixture()
        samples.index = np.arange(len(samples)) * 3 + 10
        samples.loc[samples.index[::7], features[0]] = np.nan
        query = samples.tail(1)
        train = matured_history(samples, query.date.iloc[0], 5)
        model = LogExpansionRidge().fit(train, features)
        pool = train.loc[train.security.ne(query.security.iloc[0])].copy()
        # Independent original pandas transform includes clipping and imputation.
        def reference(frame):
            x = frame[model.features].replace([np.inf, -np.inf], np.nan)
            z = (x.clip(model.lo, model.hi, axis=1).fillna(model.median) - model.mean) / model.scale
            return np.column_stack([z.to_numpy(), x.isna().to_numpy(dtype=float)])
        np.testing.assert_allclose(model.transform(pool), reference(pool), atol=1e-14)
        pool["distance"] = np.sqrt(np.mean((reference(pool) - reference(query)[0]) ** 2, axis=1))
        expected = pool.sort_values("distance", kind="stable").drop_duplicates("security").head(8)
        actual = similar_history(model, train, query, k=8, batch_size=13)
        pd.testing.assert_frame_equal(actual, expected)
        extreme = query.copy()
        extreme[features[0]] = np.inf
        np.testing.assert_allclose(model.transform(extreme), reference(extreme), atol=1e-14)

    def test_offline_runner_outputs_daily_predictions(self):
        from unittest.mock import patch
        from scripts.run_volatility_research import run
        rng = np.random.default_rng(11)
        dates = pd.bdate_range("2020-01-01", periods=300)
        ids = ["7", "2", "10", "4", "1", "11", "3", "9", "0", "6", "8", "5"]
        close = 100*np.exp(rng.normal(0, .02, (len(dates), 12)).cumsum(axis=0))
        bars = pd.DataFrame({"date": np.repeat(dates, 12), "ticker": ids*len(dates),
                             "close": close.ravel(), "adj_close": close.ravel(),
                             "open": close.ravel(), "raw_close": close.ravel(),
                             "high": (close*1.01).ravel(), "low": (close*.99).ravel(),
                             "volume": rng.uniform(1000., 10000., close.size),
                             "market_cap": np.tile(np.arange(1,13)*1e9,len(dates)),
                             "source": "compustat_wrds"})
        bars.loc[bars.index[::29], "high"] = np.nan
        financials = pd.DataFrame({"ticker": ids*3,
                                  "available_date": np.repeat(dates[[0, 120, 260]], 12),
                                  "revenues": np.tile(np.arange(1,13)*1e7, 3) * np.repeat([1., 1.2, 1.4], 12),
                                  "assets":1e8, "net_income": np.repeat([1e6, 2e6, 1.5e6], 12),
                                  "equity":5e7})
        financials.loc[13, "revenues"] = np.nan
        membership = pd.DataFrame({"ticker":ids, "from_date":dates[0],
                                   "thru_date":pd.NaT, "source":"compustat_wrds"})
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)/"input"
            root.mkdir()
            (root/"pipeline_summary.json").write_text(json.dumps({"data_policy":{"source":"compustat_wrds"}}))
            pd.DataFrame({"ticker":ids, "symbol":["S"+x for x in ids]}).to_csv(root/"tickers.csv",index=False)
            pd.DataFrame({"date":dates}).to_csv(root/"dates.csv",index=False)
            bars.to_parquet(root/"daily_bars.parquet",index=False)
            membership.to_parquet(root/"nasdaq_membership.parquet",index=False)
            financials.to_parquet(root/"financials_ttm.parquet",index=False)
            out = Path(directory)/"result"
            captured = {}
            def capture_samples(samples, feature_sets, *args, **kwargs):
                captured["samples"] = samples.copy()
                captured["feature_sets"] = feature_sets
                return walk_forward(samples, feature_sets, *args, **kwargs)
            with patch("scripts.run_volatility_research.walk_forward", side_effect=capture_samples):
                manifest = run(root,out,min_train_sessions=70,test_sessions=20,top_n=3)
            prediction = pd.read_csv(out/"walk_forward_predictions.csv")
            ranking = pd.read_csv(out/"latest_research_ranking.csv")
            self.assertEqual(prediction.date.nunique(),len(dates)-70)
            self.assertEqual(len(ranking),9)  # bottom ceil(20%) excluded each day
            self.assertEqual(manifest["status"],"RESEARCH_ONLY_NO_OPTION_BACKTEST")
            self.assertTrue(np.isfinite(ranking.pred_geometric_expansion).all())
            last = prediction.loc[prediction.date.eq(prediction.date.max())].sort_values("security")
            np.testing.assert_allclose(last.pred_full, ranking.sort_values("security").pred_log_expansion)
            self.assertTrue((out/"historical_neighbors.csv").exists())
            coverage = pd.read_csv(out/"label_coverage_by_year_termination.csv")
            self.assertEqual(coverage.eligible_rows.sum(), len(dates) * 9)
            self.assertEqual(coverage.labeled_rows.sum(), manifest["labeled_rows"])
            self.assertEqual(coverage.immature_rows.sum(), 5 * 9)
            # Compare the staged runner to the previous joint factor assembly.
            from factor_pipeline.panel import bars_long_to_panel, build_tradable_mask
            from factor_pipeline.universe import load_wrds_universe_mask
            from factor_pipeline.price_volume_factors import build_price_volume_factors
            from factor_pipeline.fundamental_factors import fundamentals_to_daily, build_fundamental_factors
            panel = bars_long_to_panel(bars, ids)
            eligible = build_tradable_mask(panel) & load_wrds_universe_mask(root, dates, ids)
            financials["available_date"] += pd.Timedelta(days=1)
            fund = build_fundamental_factors(fundamentals_to_daily(financials, dates, ids),
                                             panel["raw_close"], panel["market_cap"])
            reference_samples, reference_features = make_samples(
                {**build_price_volume_factors(panel), **fund}, panel["adj_close"], eligible)
            self.assertEqual(manifest["input_features"], reference_features)
            pd.testing.assert_frame_equal(
                captured["samples"].loc[:, reference_samples.columns], reference_samples,
                check_exact=True)
            reference = walk_forward(reference_samples,
                                     {"price": [f for f in reference_features if f.removeprefix("x__") not in fund],
                                      "full": reference_features},
                                     min_train_sessions=70, test_sessions=20, retain_features=False)
            np.testing.assert_allclose(prediction[["pred_price", "pred_full"]],
                                       reference[["pred_price", "pred_full"]], rtol=1e-12, atol=1e-12)
            reference_model = LogExpansionRidge().fit(
                matured_history(reference_samples, manifest["latest_fit_cutoff"], 5), reference_features)
            coefficients = pd.read_csv(out/"latest_coefficients.csv")
            self.assertEqual(coefficients.feature.tolist(),
                             reference_model.features + [f + "__missing" for f in reference_model.features])
            np.testing.assert_allclose(coefficients.coefficient, reference_model.coef,
                                       rtol=1e-12, atol=1e-12)
            original_samples = captured["samples"]
            original_feature_sets = captured["feature_sets"]
            # Include singleton chunks and a chunk containing no eligible names;
            # the universe-wide median and original security order must survive.
            for batch_size in (1, 3, 5):
                with self.subTest(feature_batch_size=batch_size):
                    batched_out = Path(directory)/f"batch_{batch_size}"
                    with patch("scripts.run_volatility_research.walk_forward", side_effect=capture_samples):
                        batched_manifest = run(root,batched_out,min_train_sessions=70,
                                               test_sessions=20,top_n=3,
                                               feature_batch_size=batch_size)
                    self.assertEqual(batched_manifest["feature_batch_size"], batch_size)
                    self.assertEqual(captured["feature_sets"], original_feature_sets)
                    pd.testing.assert_frame_equal(captured["samples"], original_samples, check_exact=True)
                    for filename in ("walk_forward_predictions.csv", "metrics_by_date.csv",
                                     "latest_research_ranking.csv", "latest_coefficients.csv",
                                     "historical_neighbors.csv", "label_coverage.csv",
                                     "label_coverage_by_year_termination.csv"):
                        pd.testing.assert_frame_equal(pd.read_csv(batched_out/filename),
                                                      pd.read_csv(out/filename),
                                                      check_exact=False, rtol=1e-12, atol=1e-12)
            # The second horizon must retain its own global label endpoints and
            # sampling grid while producing the same features for every batch.
            reference20, features20 = make_samples(
                {**build_price_volume_factors(panel), **fund}, panel["adj_close"], eligible,
                horizon=20)
            predictions20 = walk_forward(reference20, original_feature_sets, horizon=20,
                                         min_train_sessions=70, test_sessions=20,
                                         retain_features=False)
            model20 = LogExpansionRidge().fit(
                matured_history(reference20, predictions20.fit_cutoff.max(), 20), features20)
            for batch_size in (256, 3):
                with self.subTest(horizon=20, feature_batch_size=batch_size):
                    out20 = Path(directory)/f"h20_batch_{batch_size}"
                    with patch("scripts.run_volatility_research.walk_forward", side_effect=capture_samples):
                        run(root,out20,horizon=20,min_train_sessions=70,test_sessions=20,
                            top_n=3,feature_batch_size=batch_size)
                    pd.testing.assert_frame_equal(
                        captured["samples"].loc[:, reference20.columns], reference20,
                        check_exact=True)
                    result20 = pd.read_csv(out20/"walk_forward_predictions.csv")
                    np.testing.assert_allclose(result20[["pred_price", "pred_full"]],
                                               predictions20[["pred_price", "pred_full"]],
                                               rtol=1e-12, atol=1e-12)
                    np.testing.assert_allclose(pd.read_csv(out20/"latest_coefficients.csv").coefficient,
                                               model20.coef, rtol=1e-12, atol=1e-12)
                    if batch_size == 3:
                        for filename in ("walk_forward_predictions.csv", "metrics_by_date.csv",
                                         "latest_research_ranking.csv", "latest_coefficients.csv",
                                         "historical_neighbors.csv", "label_coverage.csv"):
                            pd.testing.assert_frame_equal(
                                pd.read_csv(out20/filename),
                                pd.read_csv(Path(directory)/"h20_batch_256"/filename),
                                check_exact=False, rtol=1e-12, atol=1e-12)

    def test_runner_rejects_invalid_feature_batch_size(self):
        from scripts.run_volatility_research import run
        for batch_size in (0, -1, 1.5):
            with self.subTest(feature_batch_size=batch_size):
                with self.assertRaisesRegex(ValueError, "feature_batch_size must be a positive integer"):
                    run("unused_input", "unused_output", feature_batch_size=batch_size)

    def test_runner_rejects_all_invalid_prices_before_building_factors(self):
        from unittest.mock import patch
        from scripts.run_volatility_research import run
        dates = pd.bdate_range("2024-01-02", periods=2)
        ids = ["A", "B", "C"]
        bars = pd.DataFrame({"date": np.repeat(dates, len(ids)), "ticker": ids * len(dates),
                             "source": "compustat_wrds", "volume": 100., "market_cap": 1e9})
        for field in ("open", "high", "low", "close", "adj_close", "raw_close"):
            bars[field] = np.nan
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "input"
            root.mkdir()
            (root / "pipeline_summary.json").write_text(json.dumps({"data_policy": {"source": "compustat_wrds"}}))
            pd.DataFrame({"ticker": ids}).to_csv(root / "tickers.csv", index=False)
            pd.DataFrame({"date": dates}).to_csv(root / "dates.csv", index=False)
            bars.to_parquet(root / "daily_bars.parquet", index=False)
            pd.DataFrame({"ticker": ids, "from_date": dates[0], "thru_date": pd.NaT,
                          "source": "compustat_wrds"}).to_parquet(root / "nasdaq_membership.parquet", index=False)
            # No financial file is needed: this failure must precede all factor work.
            with patch("scripts.run_volatility_research.build_price_volume_factors") as build:
                with self.assertRaisesRegex(ValueError, r"No eligible WRDS observations.*'adj_close': 0"):
                    run(root, Path(directory) / "result")
                build.assert_not_called()


if __name__ == "__main__":
    unittest.main()
