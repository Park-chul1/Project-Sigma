# Stock-specific residual scales

Run from the repository root using the project's Python environment. The input
must be a completed one-session factor panel. A download with only source data
does not contain the required arrays. Choose a new output directory for each run.

```bash
OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 \
python scripts/run_residual_scale.py \
  --input-dir data/processed_wrds --output-dir data/research/residual_scale_44 \
  --test-start 2025-01-01 --window 60 --min-history 20 \
  --drop-factor hl_range_20 --pool-short-history
```

Omit `--drop-factor` to keep every column. Omit `--pool-short-history` to use
unit relative scale when fewer than 20 observations are available. Use
`--test-start` inside the panel's range of **return realization dates**.

## Data contract and timing

- The script reads X.npy, r.npy, dates.csv, factor_names.csv, pipeline_summary.json,
  tradable_mask.npy, terminal_return_mask.npy and optional training_mask.npy.
  All security columns must have the same identities and order. Only
  `params.horizon = 1` is supported. A false training or tradability flag,
  a terminal return, a non-finite label, or a row with no finite retained
  exposures excludes that observation. Other missing exposures become zero.
- Row t contains exposures at close t and the return ending at close t+1.
  A factor return in this row can only be used from t+1. This research script
  does not write to the source array directory or generate trading targets.
- A seeded permutation reserves a fifth of security columns (rounded down)
  across dates. An ordinary ridge fit on the rest uses their daily mean return
  as the fixed market component, matching the existing estimator. The day's
  reference width is 1.4826 times the training residual MAD, floored at 1e-6.
  Cross-sectional fits condition on other stocks' realized returns that day.
  The diagnostic measures same-day explanatory error, not next-day prediction.
- Divide reference errors by the common width to form z. A stock's relative
  scale h at t is 1.4826 times the median absolute z over rows t−60 to t−1,
  clipped to [0.25, 4]. Missing sessions age out. Each held-out security can
  use its own past errors. It never updates another security's prior.
- Optional cold-start pooling takes the rolling median of prior daily
  median absolute z among short-history **training** names. The initial
  panel warm-up is excluded. Until enough dates are available the scale is 1.
- Fit two zero-location Student-t densities on held-out residuals before
  the split. Profile the scale for each candidate degree of freedom on z or
  z/h. Freeze both parameters for validation. To compare densities in
  the same units, the per-stock negative log likelihood adds log(h).
  The scale parameter is distinct from a standard deviation, which may
  not exist at the selected degrees of freedom.
- Weighted Gaussian ridge uses weights 1/h². For t regression the IRLS
  weights are (ν + 1)/(ν a² h² + u²), with residual u in units of the common
  width and fitted t scale a. L2 regularization applies to slopes. Iteration
  starts at Gaussian ridge and fails explicitly on nonconvergence. The
  objective may have local optima.

## Reading results

- `validation.csv` compares held-out errors in bp. The models use the same
  observation mask. Compare student with weighted_student_fixed to isolate
  scaling, then with weighted_student_refit to include recalibration.
  `daily.csv` contains per-date counts, absolute and squared error sums in
  decimal-return units. Pool these sums before computing MAE and RMSE.
- `quintiles.csv` ranks held-out names by h each day. RMS of the same
  Gaussian errors z versus z/h measures dispersion before and after scaling.
  Groups use a stable ordering for ties. Dates with fewer than five eligible
  names do not enter the quintiles. Check all five groups and `history.csv`
  before interpreting the high/low ratio. Ratios near one do not establish
  equal conditional variances.
- `summary.json` contains configuration, calibrated density scores, group
  ratios and full-universe sensitivity. `sensitivity.csv` records daily RMS
  changes in slopes and fitted stock returns when the outer 0.5% of returns
  on each side are capped. Recenter returns and keep widths fixed.
- After scoring, a separate pass recomputes the reference history using
  all eligible names. `factor_returns.npy` and `factor_returns.csv` contain
  this all-name weighted Student-t refit in decimal units. Calibration,
  insufficient-data and final unrealized rows are NaN. Match columns by
  `factor_names.csv`, especially when dropping a factor. This partial panel
  must not replace live arrays. Past preprocessing, survival and membership
  choices in the supplied inputs still affect results.
