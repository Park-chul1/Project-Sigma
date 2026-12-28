# Joint factor fitting and target timing

Daily ridge estimation fits an unpenalized cross-sectional intercept by centering **both** the neutral-imputed exposure matrix and returns on exactly the valid training rows. Previously only returns were centered. Standardizing exposures on a larger universe does not fix that inconsistency when target availability or training exclusions change the fitted rows. GCV uses the same centered design and counts the intercept's degree of freedom. The fixed ridge penalty remains `1e-4`; no regularization or EWMA parameter was tuned.

The returned coefficients are style slopes. Scores remain the current standardized exposures times past predicted slopes. The contemporaneous fitted market intercept is not forecast as expected stock alpha. Existing saved coefficient arrays retain their original semantics; changing source code does not rewrite them.

## Label availability

`predict_factor_returns(..., label_delay_sessions=1)` defaults to the historical one-session close target. At signal close `t`, it may use coefficients through `t-1`. An explicitly named next-open to following-open target is `open[t+2] / open[t+1] - 1`; at signal close `t`, only coefficients through `t-2` are observable, so it requires delay 2.

Saved experimental models include `target_availability.json`. The canonical and idealized research runners validate its `target_return_kind` and `label_delay_sessions` against configuration. A nondefault target cannot silently fall back to lag 1. The older generic factor backtest, dynamic-model loader, broker target loader and live daily jobs reject nondefault target metadata until their own timing and execution conventions support it. No live strategy or order submission is enabled by these experiments.

Terminal-event labels with unverified publication timing remain excluded from coefficient fitting. Execution still retains held corporate-action outcomes. Ordinary missing open labels stay NaN; they are never zero-imputed for regression. An unknown terminal value in a newly selected holding blocks that scenario's full performance report instead of producing an invented recovery or deleting the position.

## Frozen research comparisons

`scripts/run_frozen_model_audit.py` uses an immutable Xv2 model, a frozen pre-correction estimator, the written protocol and a frozen chronological selection JSON. It jointly refits the selected exposures; it does not take nine coefficients from a 45-variable regression and pretend that is a nine-variable fit.

The eight full-period cases compare the original 45 and selected nine under original or corrected centering, close or execution-aligned targets, and the existing broad or actual signal-day eligible training universe. The ninth control selects features using only purged 2024 outcomes and evaluates 2025. The full-period nine were selected using 2024–2025 outcomes, so all their results remain hindsight-selected diagnostics. The chronological control also uses an already researched dataset and is not a pristine prospective holdout. Every predeclared variant is reported, including losses and scenarios whose P&L cannot be completed.

Example, with explicit paths to the immutable inputs:

```text
python scripts/run_frozen_model_audit.py --source /path/to/xv2_final/model --out-dir /new/path/model_diagnostics --legacy-source /path/to/source_before/factor_pipeline/estimation.py --config /path/to/xv2_final/config.json --protocol /path/to/PROTOCOL.md --selection /path/to/selection_2024.json
```

Each model has a `MODEL_READY.json`, exact exposure-column lineage, freshly fitted coefficients, prediction arrays, target timing and training-mask hashes. Completed backtests have `BACKTEST_COMPLETE.json`; unresolved terminal holdings have `BACKTEST_BLOCKED.json` and no claimed full-period performance. `--resume-backtests --out-dir /path/model_diagnostics` continues saved models without refitting, overwriting completed outputs or retrying unresolved outcomes. Generation and backtest-execution source hashes are recorded separately.

Predictive IC, multiple-testing adjustment, forecast stability, transaction-cost sensitivity and the interpretation of individual versus joint effects are independent statistical analyses. Correct regression algebra and timing do not establish an economically useful forecast.
