# Xv2: frozen exposure definitions and independent validation

Xv2 corrects identified accounting/measurement defects. Its definitions were fixed before evaluating the resulting Sharpe or factor significance. It retains 45 columns, the existing ridge settings, prior-only 20-day EWMA, portfolio limits and holding convention. It does not select factors, thresholds or variants because they improve performance.

The archived first Xv2 coefficient arrays predate the subsequent [joint fitting and target-timing correction](model_fitting_research.md). Current source centers both X and y on exact fitted rows. Reproducing the archived coefficients therefore requires its saved source snapshot; a new current-source rebuild must retain its own provenance and output directory.

## Fixed definitions

- **Undefined ratios:** mask all nonfinite raw values before winsorization. A zero-denominator infinity is missing, not an observed extreme. Winsorize finite values at the existing 1%/99% cross-sectional bounds, z-score with existing population standard deviation, then impute missing exposure to neutral zero.
- **Schema:** retain all 45 declared factor names in deterministic source order. Neither full-period coverage nor cross-factor correlations decide the feature set. Warmup or missing data leave a declared column neutral. Coverage and correlation may be diagnosed without selecting columns.
- **TTM:** use up to the latest four known quarters with the requested minimum count, verify adjacent fiscal year/quarter ordinals and 60–120-day quarter-end spacing, and reject broken sequences. Legacy inputs without any fiscal identifiers use calendar-quarter adjacency; partially missing fiscal labels are not verified. `ttm_incomplete` is an explicit flow-only missing barrier, so a broken TTM sequence cannot forward-fill an earlier valid total. Even with consecutive quarters, a particular TTM flow that becomes unknown creates a field-level missing barrier; other valid flows remain available. Delayed releases update the known-quarter map and recompute the latest-known fiscal window at the new publication date without reverting balances to an older fiscal period. `ttm_update_end_date`, `ttm_anchor_available_date` and `ttm_anchor_availability_source` distinguish the update event from the latest balance-sheet anchor. Balance sheet fields retain their separate latest-public-report logic. Fiscal-year-end transitions that cannot be verified remain unavailable.
- **Dollar liquidity:** use recorded raw close times raw volume for liquidity factors and the existing $1m signal-date liquidity gate. Adjusted price/share factors can differ, so their product is not necessarily cash turnover. Split-adjusted price returns and adjusted share-volume statistics remain unchanged where appropriate.
- **Parkinson volatility:** square root of the rolling mean squared log high/low ratio divided by `4 log(2)`. The earlier implementation supplied variance under a volatility name.
- **Amihud:** rolling mean of each day's absolute simple adjusted-price return divided by that day's raw dollar volume, with at least 10 finite daily pairs in the 20-session window. This is not the ratio of two rolling means.
- **Growth proxy:** rename `revenue_growth_yoy` and `net_income_growth_yoy` to `revenue_growth_252d_snapshot` and `net_income_growth_252d_snapshot`. The backward-looking 252-session snapshot construction is unchanged; it is not claimed to match fiscal quarters.
- **Company numerator / security denominator:** known simultaneous securities linked to the same GVKEY cannot individually use their class cap as the complete company cap. Quarantine the seven market-based ratios (earnings yield, book-to-market, sales-to-price, cashflow-to-price, FCF yield, EV/sales and EV/operating income) for those security-days. Do not silently sum an incomplete observed NASDAQ subset. Other accounting ratios remain available. A relationship is used only within its effective link and no earlier than its first saved financial availability date, with concurrent observed positive caps.

## Limits

The offline cache lacks complete issuer market capitalizations or PERMCO mappings. Unidentified/unlisted classes, ADR conversion ratios and issuer-cap completeness remain unresolved beyond detected multiclass cases. Historical Compustat values may be restated; RDQ or a lag assumption does not verify the release of every field. Explicit conservative choices do not turn this cache into vintage filings.

Terminal accounting uses actual CRSP economic values in ex-post targets and held-position P&L. The primary factor fit excludes all terminal labels without verified information-availability timestamps. Payment/stock-delivery timing is still absent. Zero execution costs and ordinary missing-exit zero placeholders remain disclosed limitations.

The original X was independently reconstructed from source and matched byte-for-byte; that verified build consistency, not economic correctness. Xv2 is a new artifact. **Existing `data/processed_crsp/X.npy`, factor returns and old reports remain legacy until a new output is explicitly selected.** Code changes never relabel old cached arrays as fixed.

## Reproduction

Use the repository Python environment:

```text
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 python scripts/rebuild_xv2_research.py --source data/processed_crsp --out-dir data/xv2_research --config configs/idealized_crsp_ewma20.json
```

The output directory must not exist. The command reconstructs exposures from saved raw bars and quarterly financials, regenerates terminal returns and training masks, estimates new coefficients, and runs the explicit new model configuration. It preserves original source files and verifies their hashes afterwards.

Artifacts include model arrays and current summaries, `source_manifest.json`, `exposure_changes.csv`, known multiclass quarantine records, per-factor coverage, and separate backtest/HTML report outputs. `MODEL_READY.json` marks the saved X and coefficient artifacts as ready for independent statistics while the backtest finishes. Reproducing the earlier terminal-only experiment uses the archived source snapshot from before Xv2, because that experiment intentionally retained the old exposure definitions and liquidity gate.

Implementation tests use hand-computed economic invariants. An independent verifier owns separate formula, timing, schema and artifact checks. Predictive correlation, multiple-testing correction, conditioning, temporal stability and cost sensitivity are reported separately; a valid matrix need not predict returns, and a successful backtest does not prove that a matrix is valid.
