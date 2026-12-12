import numpy as np
import pandas as pd
import pytest

from factor_pipeline.residual_scale import (
    MAD_TO_SIGMA, StudentT, calibrate_t, fit_scaled_ridge, lagged_scales,
)
from scripts.run_residual_scale import density_scores, load_panel, reference_errors, run


def test_lag_window_ages_missing_sessions_and_limits_extreme_weights():
    e = np.array([[0., 100., 1.], [0., 100., 2.], [np.nan, np.inf, 1.], [2., 2., 2.]])
    s, cold = lagged_scales(e, 2, 2)
    np.testing.assert_array_equal(s[:2], 1.)
    np.testing.assert_allclose(s[2], [.25, 4., 1.5 * MAD_TO_SIGMA])
    np.testing.assert_array_equal(cold[3], [True, True, False])
    np.testing.assert_array_equal(s[3, :2], 1.)
    e[2:] = 50
    np.testing.assert_array_equal(lagged_scales(e, 2, 2)[0][:3], s[:3])


def test_short_history_prior_is_lagged_and_uses_training_names_only():
    e = np.full((7, 4), np.nan)
    e[2:4, 0] = 2.
    e[2:4, 1:3] = 9.
    train = np.array([True, False, False, False])
    s, _ = lagged_scales(e, 4, 2, training_names=train)
    assert s[3, 3] == 1.
    assert s[4, 3] == pytest.approx(2 * MAD_TO_SIGMA)
    assert s[4, 2] == 4.  # enough own history overrides the prior
    e[4:] = 0
    e[:4, 1:3] = .01
    after = lagged_scales(e, 4, 2, training_names=train)[0]
    np.testing.assert_allclose(after[:5, [0, 3]], s[:5, [0, 3]])


def test_weighted_ridge_matches_augmented_least_squares():
    rng = np.random.default_rng(8)
    x = rng.normal(size=(200, 4))
    y = rng.standard_t(3, 200)
    width = np.linspace(.25, 3., 200)
    beta, _ = fit_scaled_ridge(x, y, width, .04)
    expected = np.linalg.lstsq(np.vstack([x / width[:, None], .2 * np.eye(4)]),
                               np.r_[y / width, np.zeros(4)], rcond=None)[0]
    np.testing.assert_allclose(beta, expected, atol=1e-11)


def test_t_below_two_uses_scale_and_satisfies_score_equation():
    rng = np.random.default_rng(73)
    x = rng.normal(size=(180, 3))
    y = rng.standard_t(3, 180)
    rel = np.linspace(.3, 2., len(y))
    t = StudentT(1.7, .84)
    b, steps = fit_scaled_ridge(x, y, rel, .05, student=t, reference_width=1.2, tol=1e-11)
    r = (y - x @ b) / 1.2
    grad = x.T @ ((t.df + 1)*r / (t.df*(t.scale*rel)**2 + r**2))
    assert steps > 1
    np.testing.assert_allclose(grad, .05*b/1.2, atol=1e-7)
    with pytest.raises(ArithmeticError):
        fit_scaled_ridge(x, y, rel, student=t, reference_width=1., max_iter=1)


def test_rejects_degenerate_or_unsafe_inputs():
    with pytest.raises(ValueError):
        lagged_scales(np.ones((5, 3)), 5, 6)
    with pytest.raises(ValueError):
        fit_scaled_ridge(np.ones((2, 1)), np.ones(2), np.array([1., 0.]))
    with pytest.raises(ValueError):
        StudentT(1., np.nan)
    with pytest.raises(ValueError):
        calibrate_t(np.zeros(20))


def test_density_accounts_for_change_of_units_and_locks_calibration():
    rng = np.random.default_rng(53)
    z = rng.standard_t(4, (40, 40))
    mask = np.arange(40) % 2 == 0
    s = np.full_like(z, 2.)
    shapes, scores = density_scores(z, s, mask, 25)
    assert scores["common"]["mean_nll"] == pytest.approx(scores["per_stock"]["mean_nll"])
    z[25:] *= 5
    assert shapes == density_scores(z, s, mask, 25)[0]


def test_scaling_reduces_known_synthetic_heteroskedasticity():
    rng = np.random.default_rng(8)
    z = rng.normal(size=(200, 100))
    z[:, :50] *= .5
    z[:, 50:] *= 2.
    normalized = z / lagged_scales(z)[0]
    assert np.std(z[60:, 50:]) / np.std(z[60:, :50]) > 3.5
    assert .85 < np.std(normalized[60:, 50:]) / np.std(normalized[60:, :50]) < 1.15


@pytest.fixture
def source(tmp_path):
    root = tmp_path / "model"
    root.mkdir()
    rng = np.random.default_rng(31)
    x = rng.normal(size=(40, 80, 3))
    x[7, 11, :2] = np.nan
    returns = rng.normal(size=(40, 80)) * np.linspace(.003, .04, 80)
    terminal = np.zeros_like(returns, dtype=bool)
    terminal[11, 7] = True
    trade = np.ones_like(terminal)
    trade[12, 8] = False
    train = np.ones_like(terminal)
    train[13, 9] = False
    for key, a in dict(X=x, r=returns, tradable_mask=trade, training_mask=train,
                       terminal_return_mask=terminal).items():
        np.save(root / (key + ".npy"), a)
    (root / "pipeline_summary.json").write_text('{"params":{"horizon":1}}')
    pd.DataFrame({"date": pd.date_range("2024-12-10", periods=40)}).to_csv(root / "dates.csv", index=False)
    pd.DataFrame({"factor": ["value", "vol", "hl_range_20"]}).to_csv(root / "factor_names.csv", index=False)
    return root


def test_masks_and_dropped_exposure_are_excluded(source):
    panel = load_panel(source, "hl_range_20")
    assert not panel.valid[7, 11] and not panel.valid[-1].any()
    assert not panel.valid[11, 7] and not panel.valid[12, 8] and not panel.valid[13, 9]
    (source / "training_mask.npy").unlink()
    assert load_panel(source).valid[13, 9]
    with pytest.raises(ValueError):
        load_panel(source, "unknown")
    (source / "pipeline_summary.json").write_text('{"params":{"horizon":3}}')
    with pytest.raises(ValueError, match="one-session"):
        load_panel(source)


def test_holdout_cannot_influence_reference_fit(source):
    p = load_panel(source)
    test = np.arange(80) % 5 == 0
    z = reference_errors(p, test, .001, 30)
    p.r = p.r.copy()
    p.r[:, test] += 10.
    other = reference_errors(p, test, .001, 30)
    np.testing.assert_allclose(z[:, ~test], other[:, ~test], equal_nan=True)


def test_output_dates_no_future_leakage_and_no_overwrite(source, tmp_path):
    opts = dict(drop_factor="hl_range_20", window=8, min_history=3, pool_short_history=True)
    summary = run(source, tmp_path / "a", **opts)
    assert summary["first_validation_return"] == "2025-01-01"
    assert summary["validation"]["student"]["n"] == summary["density"]["n_validation"]
    f = np.load(tmp_path / "a/factor_returns.npy")
    assert f.shape == (40, 2)
    assert np.isnan(f[:21]).all() and np.isnan(f[-1]).all()
    assert np.isfinite(f[21:-1]).all()
    y = np.load(source / "r.npy")
    y[32:] *= -10
    np.save(source / "r.npy", y)
    run(source, tmp_path / "b", **opts)
    np.testing.assert_allclose(f[:32], np.load(tmp_path / "b/factor_returns.npy")[:32], equal_nan=True)
    with pytest.raises(FileExistsError):
        run(source, source)
