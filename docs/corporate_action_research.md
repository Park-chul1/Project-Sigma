# CRSP terminal-value accounting correction

This describes the archived terminal-only comparison. The subsequent [Xv2 protocol](xv2_research.md) additionally corrects exposure definitions and raw-dollar liquidity. Use the pre-Xv2 source snapshot to reproduce the exact earlier fixed-model comparison; use `rebuild_xv2_research.py` for the current corrected model.

The historical baseline treated every confirmed termination as 50% of the last price. That rule is removed from training targets and execution returns. Mergers, liquidations and other confirmed events use the security-specific CRSP `DelRet`; event reason codes remain in the audit. No merger-specific arbitrary recovery is inferred.

## Economic valuation and timing

The value is the ordinary exchange close on the exact `DelistingDt` times `(1 + DelRet)`, in the same split-adjusted basis as the entry when computing returns. A `DelRet` of -1 means zero terminal value and is valid. Missing/invalid returns or a missing exact basis close remain unresolved. Older closes and intraday opens are not substituted for the defined return denominator.

CIZ `DlyDelFlg=Y` terminal rows are excluded at download and rejected if supplied to price-panel construction. The execution engine uses split-adjusted `open`/`close`, not `total_return_close`, then applies the terminal value once at the exclusive event boundary `DelistingDt + 1 calendar day`. That boundary blocks new entries. It is an accounting boundary, not evidence of a cash payout or a liquidation fill.

CRSP DelRet may represent cash, securities or combined consideration. Saved metadata lacks actual payment dates, payment type, exchange ratios, successor security identifiers and the timestamp at which the value became known. Consequently this is a retrospective economic-value mark. Actual shares/cash, cash restrictions, securities delivery, short borrow obligations and realized payout timing are not represented. This work does not establish an executable strategy.

## Training and preserved strategy rules

The ex-post `r.npy` includes priced terminal outcomes. Primary coefficient fitting excludes every finite terminal target lacking a verified availability timestamp via `training_mask = tradable_mask & ~terminal_return_mask`; unresolved terminal targets are NaN and cannot enter a fit. This exclusion affects training only. Held positions keep the terminal economic return in portfolio P&L. Future pipeline builds save the training mask and event audit.

The primary rerun recalculates daily ridge coefficients, prior-only 20-day EWMA forecasts, scores and portfolio positions. The original X tensor, factor formulas, exposure preprocessing, historical universe, filters, ridge choice, holding periods and rebalancing rules are retained. X depends on historical prices/fundamentals and eligibility, not the forward target or terminal outcome, so it need not be rebuilt.

The comparison includes (1) immutable original baseline; (2) exact original planned and filled weights with corrected terminal values; (3) primary conservative refit; and (4) optional hindsight refit using terminal labels without verified availability, expressly unsuitable as a clean point-in-time test. The ordinary missing-exit 0% placeholder and zero-cost assumption are retained to isolate this change. Missing-exit counts are measured independently for every rerun.

## Reproduction and artifacts

Run `scripts/rebuild_corporate_action_research.py` with `--source` pointing to the immutable processed dataset, `--baseline` to the old backtest, `--out-dir` to a NEW experiment directory and `--config` to the original research configuration. The command refuses existing experiment directories. The research runner separately refuses nonempty output/report directories, protecting the historical baseline.

Outputs include per-event values and unresolved reasons (`corporate_action_audit.csv`), every changed training target (`changed_targets.csv`), exact fixed-order event P&L reconciliation, dataset hashes before and after, per-fit masks/coefficients/provenance, and separate daily/position reports. `comparison.json` identifies the scenarios. Summary statistics are regenerated from each fit.

References: the [WRDS-hosted CRSP data descriptions](https://wrds-www.wharton.upenn.edu/documents/396/CRSP_US_Stock_Indices_Data_Descriptions.pdf). Corporate consideration must be independently confirmed for a production ledger; stored DelRet alone cannot reconstruct that ledger.
