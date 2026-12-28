import json

import numpy as np
import pytest

from backtests.close_to_next_open_daily import DailyBacktestConfig, validate_model_target_availability
from factor_pipeline.estimation import estimate_factor_returns
from factor_pipeline.signals import predict_factor_returns


@pytest.mark.parametrize('solver', ['qr', 'normal'])
def test_masked_fit_matches_explicit_unpenalized_intercept(solver):
    rng = np.random.default_rng(53)
    X = rng.normal(size=(40, 3)) + [3., -4., 2.]
    y = 5 + X @ [.2, -.3, .1]
    mask = np.arange(40) % 3 != 0
    y[5] = np.nan
    valid = mask & np.isfinite(y)
    design = np.column_stack([np.ones(valid.sum()), X[valid]])
    penalty = np.diag([0., .7, .7, .7])
    expected = np.linalg.solve(design.T @ design + penalty, design.T @ y[valid])[1:]
    got = estimate_factor_returns(X[None], y[None], universe_mask=mask[None], min_names=10, ridge=.7, solver=solver)
    np.testing.assert_allclose(got[0], expected, atol=1e-12)


def test_gcv_counts_intercept_and_is_translation_invariant():
    rng = np.random.default_rng(11)
    X = rng.normal(size=(31, 4))
    y = X @ [.2, -.1, .3, .05] + rng.normal(size=31) * .3
    grid = [.01, .1, 1., 10., 100.]
    centered = X - X.mean(axis=0)
    losses = []
    for lam in grid:
        hat = np.ones((31, 31)) / 31 + centered @ np.linalg.solve(centered.T @ centered + lam * np.eye(4), centered.T)
        losses.append(np.mean((y - hat @ y) ** 2) / (1 - np.trace(hat) / 31) ** 2)
    options = dict(min_names=10, ridge='auto', ridge_grid=grid, return_diagnostics=True)
    f, diag = estimate_factor_returns(X[None], y[None], **options)
    shifted, shifted_diag = estimate_factor_returns((X + [9., 2., -3., 4.])[None], (y + 10)[None], **options)
    assert diag.selected_ridge.iloc[0] == grid[np.argmin(losses)]
    assert shifted_diag.selected_ridge.iloc[0] == diag.selected_ridge.iloc[0]
    np.testing.assert_allclose(shifted, f, atol=1e-12)


def test_zero_lambda_gcv_all_constant_design_is_finite():
    f, diag = estimate_factor_returns(np.ones((1, 20, 3)), np.arange(20.)[None],
        min_names=5, ridge='auto', ridge_grid=[0., .1], return_diagnostics=True)
    np.testing.assert_array_equal(f, np.zeros((1, 3)))
    assert diag.selected_ridge.iloc[0] == 0.


@pytest.mark.parametrize('method', ['latest', 'rolling', 'ewma'])
def test_execution_label_forecast_uses_only_observed_two_session_labels(method):
    f = np.arange(60., dtype=float).reshape(30, 2)
    kwargs = dict(method=method, lookback=5, min_periods=2, label_delay_sessions=2)
    before = predict_factor_returns(f, **kwargs)
    changed = f.copy()
    changed[19:] = 1e8
    after = predict_factor_returns(changed, **kwargs)
    np.testing.assert_allclose(before[:21], after[:21], equal_nan=True)
    assert not np.allclose(before[21], after[21])
    lag1 = predict_factor_returns(f, method=method, lookback=5, min_periods=2)
    np.testing.assert_allclose(before[1:], lag1[:-1], equal_nan=True)


@pytest.mark.parametrize('delay', [0, -1, 1.5, True])
def test_invalid_label_delay_rejected(delay):
    with pytest.raises(ValueError, match='positive integer'):
        predict_factor_returns(np.ones((5, 1)), label_delay_sessions=delay)


def test_nonlegacy_target_requires_matching_metadata(tmp_path):
    cfg = DailyBacktestConfig(input_dir=tmp_path, label_delay_sessions=2,
        target_return_kind='next_open_to_following_open')
    cfg.validate()
    with pytest.raises(ValueError, match='require target_availability'):
        validate_model_target_availability(tmp_path, cfg)
    metadata = {'target_return_kind': cfg.target_return_kind, 'label_delay_sessions': 2}
    (tmp_path / 'target_availability.json').write_text(json.dumps(metadata))
    assert validate_model_target_availability(tmp_path, cfg) == metadata
    with pytest.raises(ValueError, match='target_return_kind'):
        validate_model_target_availability(tmp_path, DailyBacktestConfig())
    metadata['label_delay_sessions'] = 1
    (tmp_path / 'target_availability.json').write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match='label_delay_sessions'):
        validate_model_target_availability(tmp_path, cfg)


def test_open_label_configuration_cannot_default_to_lag_one():
    with pytest.raises(ValueError, match='require label_delay_sessions'):
        DailyBacktestConfig(target_return_kind='next_open_to_following_open').validate()


def test_legacy_saved_model_consumers_reject_open_target_before_loading_arrays(tmp_path, monkeypatch):
    from factor_pipeline.saved_targets import load_pipeline_target_weights
    from live.daily_jobs import _load_static_inputs
    from scripts.run_dynamic_factor_pipeline import load_pipeline_data
    from scripts import run_backtest
    metadata = {'target_return_kind': 'next_open_to_following_open', 'label_delay_sessions': 2}
    (tmp_path / 'target_availability.json').write_text(json.dumps(metadata))
    for call in [lambda: load_pipeline_target_weights(tmp_path),
                 lambda: load_pipeline_data(tmp_path),
                 lambda: _load_static_inputs(DailyBacktestConfig(input_dir=tmp_path,
                     target_return_kind='next_open_to_following_open', label_delay_sessions=2))]:
        with pytest.raises(ValueError, match='supports only close-to-close'):
            call()
    monkeypatch.setattr('sys.argv', ['run_backtest', '--input-dir', str(tmp_path)])
    with pytest.raises(ValueError, match='supports only close-to-close'):
        run_backtest.main()


def test_ordinary_open_target_has_correct_endpoint_and_never_zero_fills_unknowns():
    import pandas as pd
    from scripts.run_frozen_model_audit import ordinary_open_targets
    dates = pd.bdate_range('2025-01-06', periods=5)
    opens = np.array([[5., 10., 10.], [10., 10., 10.], [12., np.nan, 20.], [15., 20., 30.], [18., 25., 40.]])
    meta = pd.DataFrame({'ticker': ['A', 'B', 'C'], 'delisted_utc': [None, None, dates[2]]})
    r, terminal = ordinary_open_targets(opens, dates, meta, ['A', 'B', 'C'])
    np.testing.assert_allclose(r[:3, 0], [.2, .25, .2])
    assert np.isnan(r[:2, 1]).all()
    assert r[2, 1] == pytest.approx(.25)
    assert terminal[:2, 2].all() and np.isnan(r[:, 2]).all()
    assert np.isnan(r[-2:]).all()


def test_frozen_backtests_record_unknown_event_and_continue_other_scenarios(tmp_path, monkeypatch):
    from scripts import run_frozen_model_audit as audit
    (tmp_path / 'models.json').write_text(json.dumps([{'scenario': 'unknown'}, {'scenario': 'complete'}]))
    for name in ['unknown', 'complete']:
        (tmp_path / name).mkdir()
    calls = []
    def simulated(config):
        calls.append(config.parent.name)
        if config.parent.name == 'unknown':
            raise RuntimeError('unresolved confirmed delisting terminal value; count=1, sample=2025-07-29:23428')
        output = config.parent / 'backtest'
        output.mkdir()
        (output / 'daily_returns.csv').write_text('return\n0.01\n')
        (output / 'position_outcomes.csv').write_text('ticker\n12345\n')
    monkeypatch.setattr(audit, 'run_backtest', simulated)
    audit.run_saved_backtests(tmp_path)
    blocked = json.loads((tmp_path / 'unknown/BACKTEST_BLOCKED.json').read_text())
    assert blocked['performance'] is None
    assert blocked['sampled_unresolved_events'] == [{'signal_date': '2025-07-29', 'ticker': '23428'}]
    assert not (tmp_path / 'unknown/backtest/daily_returns.csv').exists()
    assert (tmp_path / 'complete/BACKTEST_COMPLETE.json').exists()
    audit.run_saved_backtests(tmp_path)
    assert calls == ['unknown', 'complete']
