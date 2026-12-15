# Project Sigma — Equity and FX Factor Models

Project Sigma uses linear factor models to study US equities and USD/KRW. The equity model fits a cross-section of stocks each day. The FX model reuses the same regression code across a rolling window of dates for one currency pair. Both measure how much of a return the factors explain and how unusual the remaining error is.

| Study | What it measures | Start here |
| --- | --- | --- |
| [NASDAQ equities](#nasdaq-equity-model) | Cross-sectional factor returns, stock rankings and long/short portfolios | [Setup](#installation) · [Backtests](#example-run) · [Paper execution](#paper-execution) |
| [USD/KRW](#fx-research) | Daily currency moves, factor contributions and unusually large residuals | [Residual distribution](#usdkrw-residual-distribution) · [FX research guide (한국어)](https://github.com/Park-chul1/Project-Sigma/blob/d5ed2dfab126e8e4b75499e6dd60195183f3bdb4/docs/krw_factors.md) |
| [Equity residuals](#stock-specific-residual-scales) | How stock-specific volatility and heavy tails affect regression estimates | [Gaussian and Student-t experiments](docs/residual_scale.md) |

## FX research

**How much of a move in USD/KRW can other markets explain?** On 3 December 2024, USD/KRW rose by ₩21.70 per dollar. The six-factor model implied a fall of ₩2.88. The difference, **+₩24.58 per dollar**, was 5.55 standard deviations above the recent mean residual. A positive residual means the won was weaker than the model implied.

The [rolling regression](https://github.com/Park-chul1/Project-Sigma/blob/d5ed2dfab126e8e4b75499e6dd60195183f3bdb4/factor_pipeline/krw.py) fits an intercept and slopes by ordinary least squares (OLS) using QR factorization on the **previous 126 matched observations**. It then applies those coefficients to the current factor readings. The target is the simple return between New York noon quotes, in basis points (bp). The residual is the observed return minus the fitted return.

### Does the timing of Korean equity flows matter?

All four specifications use the same training windows and **1,136 evaluation dates** from 5 January 2021 to 30 December 2025.

- **Two currency factors.** The dollar basket averages EUR, GBP, CAD and CHF returns quoted in local currency per dollar. The Asia factor starts with the average of CNY, TWD and SGD returns, then removes the dollar exposure estimated over the training window. Both exclude KRW.
- **Three additional factors.** The five-factor model adds the log change in VIX, the change in the three-year yield spread (US minus Korea) and a US semiconductor basket's excess return over the US market. All three use earlier closes. The study selected the semiconductor stocks retrospectively.
- **Korean equity flow.** The sixth factor measures foreign net purchases of KOSPI equities. The two versions use flows through the prior Seoul session or through the same calendar day in Seoul.

| Rolling OLS specification | RMSE (bp) | MAE (bp) | 2025 RMSE (bp) |
| --- | ---: | ---: | ---: |
| Dollar and Asia baskets | 45.60 | 34.27 | 39.69 |
| Five factors | 43.67 | 33.23 | **39.53** |
| Five factors + prior Seoul flow | 43.98 | 33.46 | 40.10 |
| Five factors + same-day Seoul flow | **42.73** | **32.50** | 39.92 |

Same-day flow reduced full-sample RMSE by **0.94 bp** relative to five factors, but increased it by **0.38 bp** in 2025. Across all 1,136 dates the same-day model had an R² of 42.7%. Differences use unrounded errors.

**Interpretation.** The currency baskets use same-day moves, the Fed releases H.10 quotes weekly, and the study uses current data vintages. The results measure historical attribution. They do not measure next-day forecast accuracy.

### USD/KRW residual distribution

For the six-factor model with same-day flow, each z-score measures how far the current error falls from the mean of the previous 60 errors, in units of their sample standard deviation.

```python
history = errors.shift(1).rolling(60)
z = (errors - history.mean()) / history.std(ddof=1)
```

![USD/KRW residual histogram and simulated tail counts. There were 12 days with an absolute z-score of at least 3, versus 4.84 on average under Gaussian errors.](docs/krw_residuals.svg)

**Twelve days accounted for 11.1% of total squared error.** The model flagged 60 days for review at `|z| ≥ 2`. Of those, 12 reached `|z| ≥ 3`, just 1.06% of the full sample. Scores ranged from −5.95 to +5.55.

The [distribution test](https://github.com/Park-chul1/Project-Sigma/blob/d5ed2dfab126e8e4b75499e6dd60195183f3bdb4/scripts/krw_robust.py) repeats the same rolling standardization on 5,000 series of independent Gaussian errors. This accounts for the extra variation from estimating the mean and scale over short, overlapping windows.

- **Center.** For `|z| < 3`, the largest gap between the empirical and truncated normal cumulative distributions on the test grid was 0.0248 (Monte Carlo p = 0.093).
- **Tails.** The simulations averaged **4.84** days with `|z| ≥ 3`. Only 6 of 5,000 reached 12 or more (one-sided Monte Carlo p = 0.0014 with the plus-one correction).

**Did a heavier-tailed model help?** Student-t regression downweights extreme errors during fitting. With 10 degrees of freedom it yielded **42.71 bp** RMSE versus **42.73 bp** for OLS. The 95% paired block bootstrap interval for the difference spanned zero (−0.21 to +0.15 bp). The sample shows more extremes than this Gaussian benchmark predicts, with no clear improvement in RMSE from the Student-t fit.

### Reproducing the FX study

The FX scripts live on [`research/krw-factors`](https://github.com/Park-chul1/Project-Sigma/tree/research/krw-factors). Use the [sigma-data input guide](https://github.com/Park-chul1/sigma-data/blob/f9a3a6120d48c10213065169fab6fbfd621685b3/research/fx/README.md) to prepare the H.10, FRED, ECOS, KOSPI flow and CRSP inputs, then follow the [matched regression and robustness steps](https://github.com/Park-chul1/Project-Sigma/blob/d5ed2dfab126e8e4b75499e6dd60195183f3bdb4/docs/krw_factors.md). The repositories omit the raw FX inputs.

<details>
<summary>Run the analysis with a prepared six-factor panel</summary>

From the root of the FX checkout, set `panel` to the directory containing `aligned.csv`, `manifest.json` and `normalized_fx.csv`. Choose a fresh output directory for each run.

```bash
panel=../sigma-data/data/fx/derived/main-release
out=data/research/krw-replay
python scripts/run_krw.py --panel "$panel" --out "$out/ols"
python scripts/krw_robust.py --panel "$panel" \
  --reference "$out/ols/matched_six_seoul.csv" --out "$out/robust"
python scripts/krw_reversal.py --panel "$panel" \
  --folder "$out/robust" --out "$out/reversal"
```

</details>

- [`run_krw.py`](https://github.com/Park-chul1/Project-Sigma/blob/d5ed2dfab126e8e4b75499e6dd60195183f3bdb4/scripts/run_krw.py) writes `matched.csv` for the table and `matched_six_seoul.csv` for daily contributions and residuals.
- [`krw_robust.py`](https://github.com/Park-chul1/Project-Sigma/blob/d5ed2dfab126e8e4b75499e6dd60195183f3bdb4/scripts/krw_robust.py) writes `normality.json`, `errors.csv` and `metrics.csv` and compares OLS, Student-t and Kalman estimates.
- [`krw_reversal.py`](https://github.com/Park-chul1/Project-Sigma/blob/d5ed2dfab126e8e4b75499e6dd60195183f3bdb4/scripts/krw_reversal.py) checks consecutive observations and delayed entry. For 48 observations with `2 ≤ |z| < 3`, spot moved against the residual by an average of 30.49 bp by the next quote and 2.17 bp over the following interval. The first interval starts at the same quote used to calculate the signal.

## NASDAQ equity model

### Mathematical Framework

The NASDAQ pipeline uses Compustat North America data from WRDS, including historical inactive issues. Each row of `X[t]` holds one stock’s exposures at close `t`. The corresponding entry of `r[t]` is its return from that close to the next close.

The [estimator](factor_pipeline/estimation.py) subtracts the mean return of the stocks in the fit before solving for the factor returns. With **N** stocks and **K** factors, the centered response is an N-vector and the exposure matrix is N × K.

```text
y_t = r_t − mean(r_t)
y_t = X_t f_t + ε_t
```

Ordinary least squares projects the centered response onto the columns of `X_t`. When the columns are linearly independent, the solution is `f_t = (X_tᵀ X_t)⁻¹ X_tᵀ y_t`. OLS residuals are orthogonal to those columns. With ridge regularization the corresponding identity becomes `X_tᵀ ε_t = λ f_t`.

### Ridge Regression

Correlated exposures can make unregularized factor returns sensitive to small changes in the cross-section. Ridge shrinks coefficients by penalizing their squared magnitude.

```text
f_t = argmin_f ‖y_t − X_t f‖² + λ‖f‖²
```

The solution is `f_t = (X_tᵀ X_t + λI)⁻¹ X_tᵀ y_t`. The default solver avoids explicit inversion by applying QR to an augmented least-squares problem.

```text
[ X_t       ] f_t ≈ [ y_t ]
[ sqrt(λ) I ]       [  0  ]
```

[`run_clean_pipeline.py`](scripts/run_clean_pipeline.py) defaults to `--ridge 1e-4 --ridge-solver qr`. Use `--ridge auto` for per-date generalized cross-validation over a grid, or `--ridge-solver normal` for the normal-equation solver. `ridge_diagnostics.csv` records the selected penalty and observation count by date.

### Factor Exposure Matrix

The pipeline stores exposures as `X[T, N, K]` for dates, securities and factors. It applies the universe mask, winsorizes observed values and standardizes each factor across stocks on each date.

```text
z_i = (x_i − μ_t) / σ_t
```

[Preprocessing](factor_pipeline/preprocess.py) screens columns for coverage and near-duplication across the supplied panel. It can fill remaining missing standardized values with zero, representing neutral exposure. **Standardization sets the mean and scale. It does not make the distribution Gaussian.**

### Factor Set

| Family | Examples |
| --- | --- |
| [Price and volume](factor_pipeline/price_volume_factors.py) | Momentum, realized volatility, Parkinson range estimate, overnight and intraday returns, 52-week range, dollar volume, Amihud illiquidity, volume momentum, skewness and kurtosis |
| [Valuation](factor_pipeline/fundamental_factors.py) | Earnings yield, book-to-market, sales-to-price, cash-flow-to-price, free cash flow yield and enterprise value ratios |
| Profitability and quality | ROE, ROA, gross margin, operating margin, net margin and asset turnover |
| Balance sheet and growth | Debt-to-equity, current ratio, cash-to-assets, revenue growth and net income growth |

### Factor Return Forecasting

A factor return stored in row `t` depends on the close at `t+1`. At close `t`, [`predict_factor_returns`](factor_pipeline/signals.py) uses only earlier rows for the `latest`, `rolling` and `ewma` forecasts.

```python
# f_pred[t] is computed from f[:t]
alpha_t = X[t] @ f_pred[t]
```

The `zero` mode provides a baseline. The `oracle` diagnostic deliberately uses the realized return for the same row and introduces look-ahead.

### Regime Detection

The separate [dynamic factor experiment](scripts/run_dynamic_factor_pipeline.py) applies a Kalman filter to saved factor returns. It compares each innovation score with the 95th and 99th percentiles of the preceding 252 rows by default. The [blend](factors/blend.py) gives the unfiltered estimate 30% weight in normal conditions, 60% in a warning and 80% in a break. A row's classification becomes available only after its return is realized. The standard equity forecast runs independently of this experiment.

### Portfolio Construction

The [daily configuration](configs/daily_factor_backtest.yaml) targets the top and bottom deciles of the alpha ranking for long and short positions. It sets gross and net exposure limits, a position cap, a minimum number of stocks on each side, a turnover cap and a minimum alpha after estimated costs. Eligibility also depends on the universe and liquidity filters.

### Backtesting Convention

The [execution backtest](backtests/close_to_next_open_daily.py) forms targets after close `t` and attempts entry at the next open. A one-session holding period normally runs from open `t+1` to open `t+2`. This differs from the close-to-close return used to estimate factors.

- **Eligibility.** The risk layer uses the signal-date tradability mask. If a held return is still missing at evaluation, the fallback assigns −50% to a long and 0% to a short. The report records a warning and `missing_return_positions`. Confirmed terminations follow the separate [recovery rule](#data-note).
- **Timing limitation.** At [revision e4fef47](https://github.com/Park-chul1/Project-Sigma/blob/e4fef47a2a89bd37020373691d43d47f41307135/backtests/close_to_next_open_daily.py#L611-L640), the volatility, VaR and drawdown controls update P&L history immediately. The next signal can therefore use a return whose exit price is still in the future. [PR #6](https://github.com/Park-chul1/Project-Sigma/pull/6) implements a holding-period lag on a separate branch.
- **Results.** Reports include daily and cumulative returns, Sharpe ratio, maximum drawdown, turnover, gross exposure, long and short counts, return coverage, estimated costs and slippage.

### Residual and Numerical Diagnostics

The daily report computes `r[t] − X[t] @ f[t]` and standardizes those residuals across stocks on the same date. The heatmap and outlier list identify returns the factor model explains poorly. The [FX chart](#usdkrw-residual-distribution) compares one currency pair with its preceding 60 observations.

#### Stock-specific residual scales

A 2% residual can be routine for one stock and exceptional for another. The [residual scale experiment](docs/residual_scale.md) separates two questions.

- **Do stocks have different error scales?** The experiment divides errors by a daily scale based on the training residuals' median absolute deviation. It estimates each stock's relative scale `h` as 1.4826 times its median absolute standardized error over the prior 60 rows, clipped to [0.25, 4]. The default minimum is 20 observations. Weighted Gaussian ridge gives each stock weight `1/h²`.
- **Do unusually large errors still matter after scaling?** Student-t ridge iteratively reduces the influence of large standardized residuals. The experiment calibrates degrees of freedom and scale before the validation period, then freezes them. The scale remains defined even when the fitted degrees of freedom are too low for a finite variance.

The [runner](scripts/run_residual_scale.py) reserves one fifth of securities across dates. It compares held-out MAE and RMSE, negative log likelihood for common versus stock-specific Student-t scales, and dispersion across five scale groups. These tests measure how well the model explains held-out stocks given other stocks' realized returns that day. A separate all-stock refit writes research outputs without replacing the trading inputs.

## Data Note

The equity pipeline uses **Compustat through WRDS** to reconstruct the **NASDAQ** universe. Historical exchange intervals in `comp.sec_history` (`EXCHG=14`) determine membership on each date. Current active status and current ticker symbols are not used to reconstruct past membership. Model columns use stable `gvkey_iid` security identifiers, while `symbol` is retained for display and broker mapping.

Every signal date excludes the **bottom 20% by observed market capitalization** (`raw close × shares outstanding`). The filter rounds the exclusion count up, breaks ties by stable security ID and excludes stocks with missing or nonpositive capitalization. Ranking uses that date's NASDAQ members before liquidity filters. This rule also applies to shorts and cannot be undone by turnover smoothing.

For a confirmed security termination, recovery is **50% of the last valid pre-event price**, with consistent price adjustment for returns. For example, a final price of USD 80 settles at USD 40. The same underlying return is applied to long and short positions. Compustat's `security.dldtei` plus `dlrsni` provides the security-inactivation proxy. It is not an exact exchange delisting feed. An exchange departure, inactive flag, or missing quote alone never triggers this assumption. By default, missing entry or exit prices stop the run. Setting `missing_execution_policy: drop` treats missing next-open entries as unfilled.

Prices are split-adjusted daily OHLC, with raw prices retained for order sizing. The model uses split-adjusted price returns. `total_return_close` is also retained when available. Quarterly Compustat financials use announcement availability and conservative lag fallback, with year-to-date cash flows converted to quarterly increments. Standard `fundq` can contain later restatements and is not a vintage/as-reported filing database.

Compustat does not guarantee coverage of every NASDAQ-listed instrument (for example, all ETFs). Historical exchange coverage begins on 1998-04-01. The pipeline rejects earlier ranges and stops if required data are missing. It requires WRDS access to Compustat security history, security daily prices/returns, and quarterly fundamentals. See the [WRDS historical identifier documentation](https://wrds-www.wharton.upenn.edu/pages/wrds-research/database-linking-matrix/using-compustat-historical-identifier-notebook/) and [Compustat security header fields](https://www.crsp.org/wp-content/uploads/ccm_files/SecurityHeader.html).

Old provider caches and previous backtest reports are historical artifacts. Rebuild the pipeline into `data/processed_wrds` before using the new backtest or execution flow. Legacy artifacts without WRDS provenance, exchange intervals, and daily capitalization are rejected. Rebuilding removes generated target arrays in that output directory so old positions cannot be reused against new factors.

An inactivation date can lag the final quote. Unresolved quote gaps before that date still stop the execution backtest. They are not silently marked at zero or assigned an early recovery date. The 50% rule applies to return intervals that cross the confirmed event and have a valid entry basis. Forecasts currently require a one-session return horizon.

## Paper Execution

The IBKR paper workflow saves an equity order plan after the close, sizes orders using raw signal-date prices and submits the plan the next session. The FX study produces research reports only.

### Pre-trade risk checks and fill quality

- [Risk checks](live/risk.py) require positive quantities and limit prices. With a valid reference price, limits must stay within `LIMIT_PRICE_BAND` (5% by default). Orders that only reduce an existing position without crossing zero bypass size and exposure limits and can proceed without a reference price.
- Orders that add risk require a valid reference price. The per-order cap is equity × `MAX_POSITION_WEIGHT` × 1.1. The optional daily cap `MAX_DAILY_NOTIONAL_FRACTION` is off by default. Reducing orders count toward this budget.
- Projected gross exposure is capped at `RISK_MAX_GROSS_EXPOSURE` (2.0× equity by default) and absolute net exposure at `RISK_MAX_NET_EXPOSURE` (0.15×). These limits are separate from the portfolio construction targets. The checks consider larger risk-increasing orders first when rejecting orders that worsen a breach.
- The [paper submitter](live/paper_order_submitter.py) records reasons in `risk_rejections.csv` and marks rejected orders with `order_status=risk_rejected` and `risk_ok=False` in `paper_order_results.csv`.
- IBKR reports fill quantity and average price at the end of the submit wait. `paper_order_results.csv` includes `fill_rate`, `realized_slippage_bps` against the signal price (positive means a cost) and `slippage_vs_limit_bps`. Dry runs and unfilled orders have no realized slippage. The planned `execution_quality.csv` uses the fixed slippage estimate.

## Installation

These steps build the equity pipeline on `main`. The [FX study](#reproducing-the-fx-study) has separate data requirements.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Use Python 3.12 and configure your WRDS username and standard WRDS authentication (`.pgpass`/institutional access). Do not store passwords in the repository.

```bash
export WRDS_USERNAME="your_wrds_username"
```

Store the password in `~/.pgpass` (outside the repository), retaining any other database entries.

```text
wrds-pgdata.wharton.upenn.edu:9737:wrds:your_wrds_username:your_wrds_password
```

Set `chmod 600 ~/.pgpass`. Leave fields unquoted. Escape literal `:` as `\:` and `\` as `\\`. `WRDS_USERNAME` must match the username in this entry. An `export` in one terminal does not update other terminals or the IDE's already-running processes.

For authentication errors, first confirm the same credentials work on the WRDS website and complete Duo Mobile push approval from the same network/IP. PostgreSQL access supports Duo **push**. Generated passcodes and SMS are unsupported. See the [WRDS MFA instructions](https://wrds-www.wharton.upenn.edu/pages/about/log-in-to-wrds-using-two-factor-authentication/). `PAM authentication failed` means the server rejected authentication. That message alone does not distinguish incorrect credentials, account restrictions, and MFA failure. Connection errors now report a credential-free category, with a 60-second connection timeout to allow push approval.

## Example Run

Build the equity panel from the repository root.

```bash
python scripts/run_clean_pipeline.py \
  --start 2023-01-01 \
  --end 2026-01-01 \
  --out-dir data/processed_wrds
```

Evaluate the EWMA factor forecast on the saved panel.

```bash
python scripts/run_backtest.py \
  --input-dir data/processed_wrds \
  --method ewma \
  --lookback 120 \
  --quantile 0.10 \
  --ewma-halflife 20
```

Run the next-open simulation with the [timing assumptions above](#backtesting-convention).

```bash
python scripts/run_close_to_next_open_backtest.py \
  --config configs/daily_factor_backtest.yaml
```

## Main Outputs

`nasdaq_membership.parquet` stores historical exchange intervals. `daily_bars.parquet` stores WRDS prices and capitalization. Both are required by downstream jobs. `tickers.csv` records stable IDs, broker symbols, and security termination metadata.

```text
X.npy                         # T x N x K exposure tensor
r.npy                         # T x N forward returns
factor_returns.npy            # T x K estimated factor returns
factor_names.csv              # factor names
tickers.csv                   # securities
dates.csv                     # trading dates
tradable_mask.npy             # T x N tradability mask
terminal_return_mask.npy      # T x N returns crossing a termination date
ridge_diagnostics.csv         # per-date penalty and sample size
factor_diagnostics_*.csv      # preprocessing diagnostics
financials_flat.parquet       # flattened financial rows
financials_ttm.parquet        # TTM financial fields
pipeline_summary.json         # run metadata
```

## Weekday Effects

[Weekday and first-held-gap research](docs/weekday_research.md) adds optional
calendar-aware exposures and an offline comparison using stored forecasts.
With no calendar argument, the price/volume factor set is unchanged.

## Daily Volatility Research

An offline research extension reuses the WRDS price/fundamental factor builders
to predict future 5- or 20-session volatility expansion at each daily close.
It compares persistence, price-only Ridge, and price-plus-fundamental Ridge,
with training-only preprocessing, purged walk-forward evaluation and historical
analogs. The experiment ends with volatility estimates and historical comparisons.
See [experiment settings, timing, limitations and execution](docs/volatility_research.md).

## Tests

Run the equity tests from the repository root on `main`.

```bash
python -m pytest -q tests
```

The suite covers WRDS data handling, factor construction, preprocessing, ridge and Student-t estimation, signal timing, execution, reporting and paper-order checks. To run the FX tests, use the `research/krw-factors` checkout.

```bash
python -m pytest -q tests/test_krw*.py
```

## Project Structure

| Directory on `main` | Contents |
| --- | --- |
| [factor_pipeline/](factor_pipeline/) | Data access, exposure construction, regression, residual scales, signals and research models |
| [factors/](factors/) | Kalman filter, regime classification and blending |
| [backtests/](backtests/) · [configs/](configs/) | Execution simulation and configuration |
| [live/](live/) | Paper execution, order planning and risk checks |
| [scripts/](scripts/) · [tools/](tools/) | Pipeline entry points and validation utilities |
| [docs/](docs/) · [reports/](reports/) · [tests/](tests/) | Research protocols, historical outputs and tests |
