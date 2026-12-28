from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tools.summarize_model_regression import one_date_fit, summarize_window


def test_fit_matches_estimator_selection_zero_fill_and_cross_sectional_centering():
    X = np.array([[1., np.nan], [2., 1.], [9., 9.], [np.nan, np.nan], [3., 0.]])
    returns = np.array([0.1, 0.2, 0.9, 0.8, np.nan])
    beta = np.array([0.02, -0.01])
    tradable = np.array([True, True, False, True, True])
    fit = one_date_fit(X, returns, beta, tradable)
    # Only the first two observations survive; y=(-0.05, 0.05), fitted=(0.02, 0.03).
    residual = np.array([-0.07, 0.02])
    assert fit["n_observations"] == 2 and fit["fitted"]
    assert fit["mean_return"] == pytest.approx(0.15)
    assert fit["centered_R2"] == pytest.approx(1 - (residual @ residual) / 0.005)
    assert fit["residual_rmse"] == pytest.approx(np.sqrt(np.mean(residual ** 2)))
    assert fit["explained_variance"] == pytest.approx(1 - np.var(residual) / 0.0025)
    assert fit["residual_mean"] == pytest.approx(-0.025)


def test_unavailable_coefficients_and_constant_target_do_not_invent_fit():
    X = np.array([[1.], [-1.]])
    unavailable = one_date_fit(X, np.array([0.1, 0.2]), np.array([np.nan]), np.ones(2, dtype=bool))
    assert unavailable == {"n_observations": 2, "fitted": False, "n_factors": 1}
    constant = one_date_fit(X, np.array([0.1, 0.1]), np.array([0.]), np.ones(2, dtype=bool))
    assert np.isnan(constant["centered_R2"]) and constant["residual_rmse"] == 0


def test_window_uses_pooled_squared_errors_not_average_r_squared():
    rows = []
    for date, raw_returns, beta in [
        ("2024-01-02", [-0.1, 0.1], [0.1]),
        ("2024-01-03", [-0.2, 0.2], [0.]),
    ]:
        row = {"date": date}
        row.update(one_date_fit(np.array([[-1.], [1.]]), np.array(raw_returns), np.array(beta), np.ones(2, dtype=bool)))
        rows.append(row)
    result = summarize_window(pd.DataFrame(rows), "2024-01-01", "2024-12-31")
    assert result["observations_on_fitted_dates"] == 4
    assert result["mean_daily_centered_R2"] == pytest.approx(0.5)
    assert result["pooled_centered_R2"] == pytest.approx(0.2)
    assert result["pooled_residual_rmse"] == pytest.approx(np.sqrt(0.08 / 4))
