"""Lagged stock-specific scales for one-session cross-sectional factor models."""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import pandas as pd

from .estimation import _solve_ridge_normal

MAD_TO_SIGMA = 1.4826022185


def lagged_scales(
    errors: np.ndarray,
    window: int = 60,
    min_history: int = 20,
    *,
    training_names: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return relative widths and a mask of names with insufficient history.

    errors[t] uses the return from t to t+1. The latest usable row at t is
    therefore t-1. Missing sessions still age. Optionally pool past errors
    of other short-history names, using only the fit universe for this prior.
    """
    if errors.ndim != 2 or not 1 <= min_history <= window:
        raise ValueError("Expected [sessions, names] and 1 <= min_history <= window")
    abs_errors = pd.DataFrame(np.where(np.isfinite(errors), np.abs(errors), np.nan))
    median = abs_errors.shift(1).rolling(window, min_periods=min_history).median()
    cold = median.isna().to_numpy()
    if training_names is not None:
        if training_names.shape != (errors.shape[1],) or training_names.dtype != np.bool_:
            raise ValueError("Expected a boolean training-name vector")
        # Membership is determined before each return. Do not treat the
        # common panel warm-up as evidence about newly listed stocks.
        peers = abs_errors.where(cold & training_names)
        peers.iloc[:min_history] = np.nan
        daily = peers.median(axis=1)
        prior = daily.shift(1).rolling(window, min_periods=min_history).median()
        median = median.where(~cold, prior, axis=0)
    scales = (MAD_TO_SIGMA * median).clip(lower=0.25, upper=4.0).fillna(1.0)
    return scales.to_numpy(), cold


def reference_fit(x: np.ndarray, y: np.ndarray, ridge: float):
    """Match the pipeline's unweighted response centering and Gaussian ridge."""
    center = float(y.mean())
    beta = _solve_ridge_normal(x, y - center, ridge)
    resid = y - center - x @ beta
    width = MAD_TO_SIGMA * np.median(np.abs(resid - np.median(resid)))
    return center, beta, max(float(width), 1e-6)


@dataclass(frozen=True)
class StudentT:
    """Location-scale t distribution. No finite variance assumption."""
    df: float
    scale: float

    def __post_init__(self):
        if not (math.isfinite(self.df) and self.df > 0
                and math.isfinite(self.scale) and self.scale > 0):
            raise ValueError("Student-t df and scale must be finite and positive")

    def nll(self, z: np.ndarray) -> np.ndarray:
        v = self.df
        constant = (math.lgamma(v / 2) - math.lgamma((v + 1) / 2)
                    + 0.5 * math.log(v * math.pi) + math.log(self.scale))
        return constant + (v + 1) / 2 * np.log1p((z / self.scale) ** 2 / v)


def calibrate_t(z: np.ndarray) -> StudentT:
    """Profile zero-location t likelihood over df using calibration dates only."""
    z = np.asarray(z, dtype=float)
    if z.ndim != 1 or not z.size or not np.isfinite(z).all() or not z.any():
        raise ValueError("Need finite, non-degenerate calibration errors")
    z2 = z * z
    candidates = []
    for df in (1., 1.2, 1.4, 1.5, 1.6, 1.7, 1.8, 1.9, 2., 2.1, 2.2, 2.3,
               2.4, 2.5, 2.6, 2.7, 2.8, 2.9, 3., 3.2, 3.5, 4., 5., 6., 8., 10., 15., 20., 30., 50.):
        # The likelihood derivative in log(scale) is monotone. Bound the
        # search so ties at zero cannot collapse the density to a point mass.
        lo, hi = 1e-6, max(1., float(np.max(np.abs(z))))
        for _ in range(36):
            s = math.sqrt(lo * hi)
            if (z2 / (df * s * s + z2)).mean() > 1 / (df + 1):
                lo = s
            else:
                hi = s
        candidates.append(StudentT(df, math.sqrt(lo * hi)))
    return min(candidates, key=lambda t: t.nll(z).mean())


def fit_scaled_ridge(
    x: np.ndarray,
    y: np.ndarray,
    relative: np.ndarray,
    ridge: float = 1e-4,
    *,
    student: StudentT | None = None,
    reference_width: float | None = None,
    max_iter: int = 3000,
    tol: float = 1e-8,
) -> tuple[np.ndarray, int]:
    """Fit centered returns with inverse-square weights and optional t IRLS.

    y must already have the training market mean removed. Use the same
    cross-sectional MAD as the reference fit when comparing tail treatments.
    The L2 penalty is on slopes in units of this common width.
    """
    if (x.ndim != 2 or not len(x) or not x.shape[1] or y.shape != (len(x),)
            or relative.shape != y.shape or not np.isfinite(x).all()
            or not np.isfinite(y).all() or not np.isfinite(relative).all()
            or np.any(relative <= 0) or not np.isfinite(ridge) or ridge <= 0):
        raise ValueError("Expected finite aligned x, y, positive relative scales and ridge")
    if max_iter < 1 or not np.isfinite(tol) or tol <= 0:
        raise ValueError("Invalid convergence settings")
    if student is None:
        return _solve_ridge_normal(x / relative[:, None], y / relative, ridge), 1
    if reference_width is None or not np.isfinite(reference_width) or reference_width <= 0:
        raise ValueError("Positive reference_width required for Student-t")
    z = y / reference_width
    b = _solve_ridge_normal(x, z, ridge)
    denom = student.df * (student.scale * relative) ** 2
    penalty = ridge * np.eye(x.shape[1])
    for step in range(1, max_iter + 1):
        w = (student.df + 1) / (denom + (z - x @ b) ** 2)
        xtw = x.T * w
        updated = np.linalg.solve(xtw @ x + penalty, xtw @ z)
        if np.max(np.abs(updated - b)) <= tol * (1 + np.max(np.abs(updated))):
            return updated * reference_width, step
        b = updated
    raise ArithmeticError(f"Student-t failed to converge after {max_iter} iterations")
