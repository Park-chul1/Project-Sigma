import numpy as np
import pandas as pd
import pytest

from factor_pipeline.preprocess import apply_universe_mask, build_exposure_tensor, preprocess_factor_dict
from factor_pipeline.estimation import estimate_factor_returns


def test_build_exposure_tensor_filters_and_fills_missing():
    dates = pd.date_range("2024-01-01", periods=5, freq="B")
    tickers = list("ABCDE")
    good = pd.DataFrame(np.arange(25, dtype=float).reshape(5, 5), index=dates, columns=tickers)
    sparse = pd.DataFrame(np.nan, index=dates, columns=tickers)
    factors = {"good": good, "sparse": sparse}

    X, names, diag = build_exposure_tensor(
        factors,
        min_names=3,
        min_factor_coverage=0.1,
        fill_missing=True,
    )

    assert names == ["good"]
    assert X.shape == (5, 5, 1)
    assert np.isfinite(X).all()
    assert diag.set_index("factor").loc["sparse", "kept"] == False


def test_build_exposure_tensor_applies_universe_mask_before_zscore():
    dates = pd.date_range("2024-01-01", periods=1, freq="B")
    tickers = ["A", "B", "DEAD"]
    raw = pd.DataFrame([[1.0, 2.0, 100.0]], index=dates, columns=tickers)
    universe_mask = pd.DataFrame([[True, True, False]], index=dates, columns=tickers)

    X, names, _ = build_exposure_tensor(
        {"value": raw},
        min_names=2,
        min_factor_coverage=0.1,
        fill_missing=True,
        universe_mask=universe_mask,
    )

    assert names == ["value"]
    assert X.shape == (1, 3, 1)
    np.testing.assert_allclose(X[0, :, 0], [-1.0, 1.0, 0.0])


def test_build_exposure_tensor_drops_nearly_duplicate_factors():
    dates = pd.date_range("2024-01-01", periods=4, freq="B")
    tickers = list("ABCDE")
    base = pd.DataFrame(
        np.arange(20, dtype=float).reshape(4, 5),
        index=dates,
        columns=tickers,
    )
    factors = {
        "mom_1": base,
        "rev_1_like": -base,
        "size": pd.DataFrame(
            np.tile([0.0, 2.0, 1.0, 4.0, 3.0], (4, 1)),
            index=dates,
            columns=tickers,
        ),
    }

    X, names, diag = build_exposure_tensor(
        factors,
        min_names=3,
        min_factor_coverage=0.1,
        fill_missing=True,
        max_factor_corr=0.999,
        corr_min_overlap=1,
    )

    assert names == ["mom_1", "size"]
    assert X.shape == (4, 5, 2)
    row = diag.set_index("factor").loc["rev_1_like"]
    assert row["kept"] == False
    assert row["drop_reason"] == "high_corr"
    assert row["corr_with"] == "mom_1"
    assert abs(row["corr_value"] + 1.0) < 1e-12


@pytest.mark.parametrize("fill_missing", [False, True])
@pytest.mark.parametrize("masked", [False, True])
def test_consuming_tensor_build_matches_legacy_stack_and_preserves_default_inputs(fill_missing, masked):
    rng = np.random.default_rng(61)
    dates = pd.bdate_range("2024-01-01", periods=7)
    names = list("ABCDEFGH")
    raw = pd.DataFrame(rng.normal(size=(7, 8)), index=dates, columns=names)
    raw.iloc[0, 0] = np.nan
    raw.iloc[2, 4] = np.inf
    raw.iloc[-1] = np.nan
    factors = {"value": raw, "inverse_duplicate": -raw, "other": raw**2, "sparse": raw * np.nan}
    originals = {name: frame.copy() for name, frame in factors.items()}
    universe = pd.DataFrame(True, index=dates, columns=names) if masked else None
    if universe is not None:
        universe.iloc[1:3, 2:4] = False
    params = dict(min_names=3, min_factor_coverage=.1, corr_min_overlap=3)
    processed, expected_diag = preprocess_factor_dict(apply_universe_mask(factors, universe), **params)
    expected_names = list(processed)
    expected = np.stack([
        np.where(np.isfinite(frame), frame, 0.) if fill_missing else frame.to_numpy(dtype=float)
        for frame in processed.values()
    ], axis=2)
    default, default_names, default_diag = build_exposure_tensor(
        factors, universe_mask=universe, fill_missing=fill_missing, **params,
    )
    for name in originals:
        pd.testing.assert_frame_equal(factors[name], originals[name])
    consumed, consumed_names, consumed_diag = build_exposure_tensor(
        factors, universe_mask=universe, fill_missing=fill_missing, consume_input=True, **params,
    )
    assert factors == {}
    assert default_names == consumed_names == expected_names
    np.testing.assert_array_equal(default, expected)
    np.testing.assert_array_equal(consumed, expected)
    assert default.flags.c_contiguous and consumed.flags.c_contiguous
    pd.testing.assert_frame_equal(default_diag, expected_diag)
    pd.testing.assert_frame_equal(consumed_diag, expected_diag)


def test_consuming_all_dropped_factors_retains_date_and_security_dimensions():
    factors = {"missing": pd.DataFrame(np.nan, index=range(3), columns=list("ABCD"))}
    X, names, diagnostics = build_exposure_tensor(factors, min_names=2, consume_input=True)
    assert factors == {}
    assert X.shape == (3, 4, 0)
    assert names == []
    assert diagnostics["drop_reason"].tolist() == ["low_coverage"]


def test_ridge_estimation_works_when_factor_count_exceeds_names():
    rng = np.random.default_rng(7)
    T, N, K = 4, 8, 12
    X = rng.normal(size=(T, N, K))
    beta = rng.normal(size=K)
    r = np.einsum("tnk,k->tn", X, beta) + rng.normal(scale=0.01, size=(T, N))

    f = estimate_factor_returns(X, r, min_names=5, ridge=1e-2)

    assert f.shape == (T, K)
    assert np.isfinite(f).all()


def test_auto_ridge_estimation_returns_diagnostics_with_qr_solver():
    rng = np.random.default_rng(11)
    T, N, K = 3, 20, 4
    X = rng.normal(size=(T, N, K))
    beta = rng.normal(size=K)
    r = np.einsum("tnk,k->tn", X, beta) + rng.normal(scale=0.05, size=(T, N))

    f, diag = estimate_factor_returns(
        X,
        r,
        min_names=10,
        ridge="auto",
        ridge_grid=[1e-6, 1e-4, 1e-2],
        solver="qr",
        return_diagnostics=True,
    )

    assert f.shape == (T, K)
    assert np.isfinite(f).all()
    assert diag["selected_ridge"].isin([1e-6, 1e-4, 1e-2]).all()
    assert (diag["n_observations"] == N).all()


def test_parallel_estimation_matches_serial():
    rng = np.random.default_rng(19)
    T, N, K = 8, 30, 5
    X = rng.normal(size=(T, N, K))
    beta = rng.normal(size=K)
    r = np.einsum("tnk,k->tn", X, beta) + rng.normal(scale=0.03, size=(T, N))

    serial, serial_diag = estimate_factor_returns(
        X,
        r,
        min_names=10,
        ridge="auto",
        ridge_grid=[1e-6, 1e-4, 1e-2],
        solver="qr",
        n_jobs=1,
        return_diagnostics=True,
    )
    parallel, parallel_diag = estimate_factor_returns(
        X,
        r,
        min_names=10,
        ridge="auto",
        ridge_grid=[1e-6, 1e-4, 1e-2],
        solver="qr",
        n_jobs=3,
        return_diagnostics=True,
    )

    np.testing.assert_allclose(parallel, serial, equal_nan=True)
    np.testing.assert_allclose(parallel_diag["selected_ridge"], serial_diag["selected_ridge"])
    assert parallel_diag["n_jobs"].eq(3).all()


def test_estimation_respects_universe_mask():
    X = np.ones((1, 3, 1), dtype=float)
    r = np.array([[0.01, 0.02, 0.03]], dtype=float)
    universe_mask = np.array([[True, True, False]])

    f = estimate_factor_returns(
        X,
        r,
        min_names=3,
        ridge=1e-2,
        universe_mask=universe_mask,
    )

    assert np.isnan(f[0, 0])
