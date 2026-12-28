# Idealized WRDS / CRSP backtest: 20-day EWMA

> Historical baseline protocol. The original 50% terminal recovery rule and headline numbers below are retained as the archived comparison, not the current accounting policy. See [corporate-action correction](corporate_action_research.md) for CRSP terminal values, conservative training-label availability and separate reruns. The runner now refuses to overwrite existing output directories.

This protocol records the preliminary research assumptions authorized on October 23, 2026. The purpose is to calculate hypothetical portfolio performance while preserving the existing model and daily selection rules. A later version must replace the simplified execution and missing-return assumptions before treating results as achievable trading performance.

The user explicitly selected the existing **20-day EWMA only** and accepted a **0% return placeholder for an entered position whose exit price is missing**. The user also requested that the need for a less idealized follow-up be documented. This protocol does not authorize live orders.

## Model and forecast

The run uses the rebuilt WRDS data in `data/processed_crsp`: CRSP prices and historical security information, with Compustat fundamentals linked through dated security identifiers. The saved 2023–2025 exposure tensor contains 45 factors. This backtest reuses the existing `X.npy`, forward-return targets, and daily ridge estimates; it does not rebuild X or change the factor formulas.

For each signal date `t`, the historical daily coefficient vector `f[t]` was estimated from `X[t]` and the subsequent close-to-close return. That realized coefficient is unavailable at the signal close. The forecast therefore uses only coefficient rows strictly before `t`:

```text
forecast_coefficients[t] = EWMA(previous 20 daily coefficient rows)
stock_score[t] = X[t] @ forecast_coefficients[t]
```

The EWMA half-life is 20 trading days, with at least five finite observations per factor. It is a truncated 20-day, exponentially weighted window, not a simple rolling mean. Coefficients requiring a future outcome at the signal time are excluded. Forecasts are calculated using the full saved history before selecting the 2024–2025 evaluation window, retaining 2023 as warm-up history.

This is a daily rolling forecast, not one frozen model trained once on 2023. It is also not a fully untouched out-of-sample test: factor coverage and correlation screening used the full saved window, and standard Compustat history can contain later restatements. A regression's in-sample R² is not a backtest return or a measure of forecast accuracy.

## Portfolio settings retained

| Setting | Research-run value |
|---|---|
| Evaluation window | 500 entry/return dates, January 3, 2024 through December 30, 2025 |
| Universe | Historical NASDAQ membership, including historical inactive securities |
| Market-cap exclusion | Bottom 20% on each signal date; missing/nonpositive market cap excluded |
| Minimum price | $5 using the existing raw-price screen |
| Minimum dollar volume | $1 million **on the signal day** |
| Long / short selection | Top 10% / bottom 10% of eligible scores |
| Target gross exposure | 100% |
| Maximum individual position | 2% of portfolio equity |
| Maximum absolute net exposure | 10% |
| Turnover limit | No additional turnover cap |
| Effective minimum absolute alpha | 8 basis points, preserved from the prior configuration |
| Illustrative initial equity | $100,000 |

The proposed $500,000 liquidity threshold was **not adopted**. A trailing-average dollar-volume filter was also not adopted. Small assumed capital motivates this simplified experiment; it does not prove that an opening-auction fill or stock borrow would have been available.

The old effective alpha filter combined 3 basis points of modeled trading costs and a 5-basis-point minimum net signal. The idealized run retains the same 8-basis-point selection floor through `min_alpha_threshold`, even though the performance calculation deducts zero costs. This avoids changing selection merely because the cost assumption changes.

## Timing and idealized execution

Signals use information available at close `t`. A selected position enters at open `t+1` and is scheduled to exit at open `t+2`. This preserves the existing one-session holding convention. The regression target remains close-to-close; the portfolio execution convention is open-to-open.

The runner retains the full 2024–2025 data panels but opens positions only when both scheduled entry and exit sessions are inside the sample. Entry dates span January 3, 2024 through December 30, 2025; corresponding scheduled exits span January 4, 2024 through December 31, 2025. It excludes an entry on December 31, 2025 because that holding would require a January 2, 2026 exit beyond the available data. It does not substitute a same-day closing price for that final open-to-open interval. This sample-boundary exclusion is separate from a particular security having a missing price on an otherwise available session.

The preliminary calculation assumes:

- Perfect fills for the modeled position whenever the required recorded price is available.
- Zero transaction fees, slippage, market impact, and short borrowing costs.
- No opening-auction participation limit, borrow availability restriction, financing constraint, or integer-share sizing constraint in the weighted-return calculation.
- Daily portfolio construction using the existing signals and eligibility rules.

The $100,000 starting equity scales the displayed equity curve. It is not evidence that the return calculation models actual shares, available cash, or borrowing capacity.

## Missing prices and delistings

| Situation | Explicit treatment |
|---|---|
| Entry price unavailable | The order is unfilled. Its allocation is not redistributed to other securities. |
| Filled position has no observable scheduled exit, without a priceable confirmed delisting | Assign **0% return at the original portfolio weight** for that observation. Keep the position in the diagnostic records. |
| Confirmed, priceable delisting | Retain the existing settlement assumption: recovery of 50% of the final valid pre-event price. |
| Quote midpoint exists without a recorded opening trade | Do not substitute the midpoint as an execution price. Apply the explicit missing-exit rule where appropriate. |

The zero-return placeholder must not delete the trade, renormalize the other portfolio weights, invent an exit quote, or imply that an actual break-even exit occurred. Zero is an unobserved-outcome assumption, not a measured return. Delisting treatment takes precedence when the existing confirmed-event settlement can be priced; a missing quote alone does not imply delisting.

This simplified calculation ends the modeled holding at its planned exit even when a zero-return placeholder is required. It **does not carry stuck inventory or reserve its cash/collateral across later dates**. Subsequent portfolio construction can therefore use capacity that a real unresolved position might have tied up. This is a deliberate limitation of the preliminary run.

Missing exits are concentrated in illiquid securities and trading interruptions. Their small share of all position entries is not sufficient reason to assume their omitted returns are unbiased. Reports must retain the affected security, signal/entry/exit dates, original weight, and assumption flag so a later version can replace every placeholder.

## Outputs and interpretation

The dedicated research configuration is `configs/idealized_crsp_ewma20.json`. Run artifacts belong in `data/backtests/idealized_crsp_ewma20`, with reports in `reports/backtests/idealized_crsp_ewma20`. They must remain separate from prior corrected backtests and ordinary strict execution runs.

Run the dedicated calculation with:

```bash
python scripts/run_idealized_backtest.py --config configs/idealized_crsp_ewma20.json
```

Expected data artifacts are `daily_returns.csv`, `position_outcomes.csv`, `missing_exit_assumptions.csv`, `summary.json`, `metadata.json`, `sensitivity.csv`, and `sensitivity_daily_returns.csv`. The report is `reports/backtests/idealized_crsp_ewma20/report.html`, with `equity.png` alongside it.

Any headline cumulative return, annualized volatility, Sharpe ratio, or drawdown must be labeled **idealized gross performance with missing-exit returns assumed zero**. Report the number and original weighted exposure of zero-return observations alongside performance. Include sensitivity scenarios that vary those assumed outcomes at the same weights; these scenarios are hypothetical and do not estimate actual missing returns.

Results from this protocol can support preliminary research about the model under the stated assumptions. They cannot establish executable performance, validate the missing-price convention, or serve as a clean provider-only comparison with archived runs that use different universes and execution rules.

## Recorded preliminary result

The completed 500-interval run produced the following **idealized gross performance with missing-exit returns assumed zero**. These results are provisional under the assumptions above; see the [full report](../reports/backtests/idealized_crsp_ewma20/report.html).

| Metric | Result |
|---|---|
| Cumulative return | +46.39% |
| Average daily turnover, half the absolute weight change | 45.55% |
| Average daily traded notional relative to equity | 91.09% |
| Annualized return | +21.18% |
| Annualized volatility | 15.34% |
| Sharpe ratio, zero risk-free rate | 1.33 |
| Maximum drawdown | −14.93% |
| Zero-return missing exits | 131 positions across 98 dates |
| Confirmed delisting settlements using 50% recovery | 63 |

Assigning a 10% adverse return to each missing-exit position at its original weight reduces cumulative return to +38.92%; a 50% adverse return reduces it to +12.62%. These are hypothetical sensitivity scenarios, not measured missing outcomes or bounds on the true result. Dynamic risk controls are disabled in this run pending a correction to when realized returns become available to those controls.

## Required follow-up: make the simulation less idealized

- [ ] Track actual shares, cash, short collateral, and outstanding orders across dates. Carry unresolved holdings until a documented exit or settlement, with their capital unavailable for new trades.
- [ ] Model halts, suspensions, resumed trading, and missing opening auctions explicitly. Distinguish valuation marks from execution prices and flag stale valuations.
- [ ] Apply splits, dividends, mergers, and other corporate actions consistently during both scheduled and extended holdings.
- [ ] Replace zero costs with documented fees, spreads, slippage, market impact, financing, and stock-borrow assumptions. Model short availability and recalls.
- [ ] Add capacity and participation constraints, including opening-auction liquidity, and test robustness to capital size and trailing liquidity measures.
- [ ] Use verified delisting proceeds where available and audit remaining settlements instead of relying exclusively on the 50% recovery assumption.
- [ ] Freeze factor screening and research choices using a training window; specify warm-up, validation, and untouched test periods. Assess the effect of restated versus as-reported fundamental data.
- [ ] Correct realized-return availability timing before enabling dynamic risk controls, so portfolio decisions use only outcomes already observable at that decision time. Keep these controls disabled until verified.
- [ ] Resolve and audit every missing entry/exit observation against source flags and market events. Retain assumption counts, original exposure, and stress results until actual outcomes are established.
- [ ] Reconcile the intended forecast horizon with execution timing and compare a fully documented realistic run against this preserved idealized baseline.
