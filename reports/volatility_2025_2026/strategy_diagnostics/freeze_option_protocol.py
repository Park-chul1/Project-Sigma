"""Freeze exploratory option strategy rules before fetching any option outcomes."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent / "option_backtest_2025"


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    protocol_path = OUT / "frozen_protocol.json"
    if protocol_path.exists():
        raise FileExistsError("Preserve the original frozen protocol")
    history_path = ROOT / "reports/volatility_2025_2026/strategy_diagnostics/expectancy_selected_history.csv"
    calendar_path = ROOT / "data/processed_wrds_2019_2026/dates.csv"
    calendar = pd.DatetimeIndex(pd.read_csv(calendar_path, parse_dates=["date"]).date)
    if not calendar.is_unique or not calendar.is_monotonic_increasing:
        raise ValueError("Trading calendar must be unique and ordered")
    history = pd.read_csv(history_path, parse_dates=["date"], dtype={"security": str})
    first = calendar.get_loc(pd.Timestamp("2025-01-02"))
    baskets, cohorts = [], []
    for index in range(first, len(calendar) - 21, 20):
        signal, entry, exit_ = calendar[index], calendar[index + 1], calendar[index + 21]
        if exit_.year > 2025:
            break
        selected = history.loc[history.date.eq(signal)].copy().sort_values("rank")
        if len(selected) != 10:
            raise ValueError(f"Expected 10 fixed historical selections on {signal}")
        if selected.security.duplicated().any():
            raise ValueError("Duplicate underlying within basket")
        cohort = len(cohorts) + 1
        selected["cohort"] = cohort
        selected["signal_date"] = signal
        selected["entry_date"] = entry
        selected["exit_date"] = exit_
        selected["expiry_min"] = exit_ + pd.Timedelta(days=7)
        selected["expiry_max"] = exit_ + pd.Timedelta(days=35)
        baskets.append(selected)
        cohorts.append({"cohort": cohort, "signal_date": str(signal.date()), "entry_date": str(entry.date()),
                        "exit_date": str(exit_.date()), "expiry_min": str(selected.expiry_min.iloc[0].date()),
                        "expiry_max": str(selected.expiry_max.iloc[0].date()), "slots": len(selected)})
    slots = pd.concat(baskets, ignore_index=True)
    OUT.mkdir(parents=True, exist_ok=True)
    # Do not transmit future outcomes to the data-fetch or contract-selection stage.
    columns = ["cohort", "signal_date", "entry_date", "exit_date", "expiry_min", "expiry_max", "rank",
               "security", "symbol", "rv_past", "pred_full"]
    cohort_path = OUT / "frozen_cohort_slots.csv"
    slots[columns].to_csv(cohort_path, index=False)
    pd.DataFrame(cohorts).to_csv(OUT / "frozen_cohorts.csv", index=False)
    protocol = {
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "EXPLORATORY_NEW_STRATEGY_RULES_FIXED_BEFORE_OPTION_OUTCOMES",
        "source_sha256": {str(history_path.relative_to(ROOT)): sha(history_path),
                          str(calendar_path.relative_to(ROOT)): sha(calendar_path),
                          str(cohort_path.relative_to(ROOT)): sha(cohort_path)},
        "signal": "Full H20 original top10, unchanged; select from existing ex-ante ranking before future outcome availability. No lower-ranked replacement.",
        "signal_calendar": "2025-01-02 then every 20 actual trading sessions in the audited source calendar; only cohorts whose exit falls in 2025.",
        "entry": "Next trading session closing OptionMetrics bid/ask snapshot; this is one full session after the signal close.",
        "exit": "Closing snapshot 20 trading sessions after entry; adjacent cohorts may exit and enter at the same close. Cash is reused only after prior exits.",
        "expiry": "Select the nearest expiry in inclusive [exit_date+7 calendar days, exit_date+35 calendar days] for which an eligible matched call/put pair exists at entry.",
        "strike": "At the selected expiry, choose the matched call/put strike nearest the entry underlying closing spot in absolute dollars; lower strike breaks exact-distance ties. OptionMetrics strike_price is scaled by 1000.",
        "eligible_entry_pair": "One call and one put with identical underlying, strike, expiry, and ordinary deliverable/multiplier. Require finite positive asks, finite nonnegative bids, bid<=ask, and same-day nonmissing positive underlying spot. Identify nonstandard contracts from available metadata before selecting.",
        "duplicate_pair_tie": "Sort each leg by option identifier and choose the lowest identifier, provided metadata identifies an ordinary standard contract; no outcome-based selection.",
        "contract_identity": "Retain entry optionid for both exit legs. Do not match a different strike/expiry contract after a split. Unresolved deliverable adjustment is unresolved P&L, not a zero or silent exclusion.",
        "missing_entry": "No mapping, no qualifying expiry/pair, invalid entry quotes or no eligible standard contract leaves that original slot as cash; never replace it with another stock.",
        "missing_exit": "After entering, missing/invalid exit or unresolved adjustment remains unknown P&L; do not select contracts based on exit availability or classify an unknown as cash.",
        "pricing": "Buy both legs at recorded closing asks, sell both at recorded closing bids. Entry and exit markets may not be synchronously executable; daily quote snapshots remain a limitation.",
        "allocation": "Ten fixed equal premium-budget slots per cohort; unfilled slots retain cash at zero interest. Fractional straddle quantities assumed to normalize equal premium weights; whole-contract feasibility not established. No leverage or stock delta hedges.",
        "gross_trade_roi": "(100*(exit_call_bid+exit_put_bid)-100*(entry_call_ask+entry_put_ask))/(100*(entry_call_ask+entry_put_ask))",
        "commission_scenarios_usd_per_contract_per_leg_per_side": [0.0, 0.65, 1.0, 2.0],
        "commission_formula": "Four contracts/sides per straddle round trip, so total commission=4*scenario_usd. Net ROI subtracts this from gross dollar P&L before division by entry premium.",
        "cohort_roi": "Sum filled-slot trade ROIs divided by 10; unfilled cash slots contribute zero. Any unknown entered slot makes exact cohort ROI unknown.",
        "unknown_bounds": "For an entered long option position with unresolved exit, economic gross ROI lower bound -100% and no finite upper bound. Show conservative liquidation-at-zero stress (plus commissions) separately from measured P&L. It is not an observed return or a prediction.",
        "compounding": "Compute exact sequential compounded cohort return only when all entered trades have known exits and cohort exits do not exceed subsequent entries; otherwise exact compounded return is unidentified.",
        "performance_summary": ["Selected/filled/unfilled/unknown coverage", "Known-trade mean/median net ROI and positive-return frequency", "Fixed-ten-slot cohort ROI", "Descriptive cohort dispersion and concentration", "Zero-value-exit stress for unknown positions, explicitly labeled"],
        "limitations": ["No tuning after option outcomes in this run", "2025 is already-inspected development evidence, not a new untouched validation period", "Closing-signal volatility target was not designed for next-session-close entry, so the original 54% frequency is not the win probability here", "No time-synchronized execution guarantees, market impact, exercise mechanics or live-order implementation", "Original Compustat vintage/revision and survivorship/missingness limitations remain"],
        "n_cohorts": len(cohorts), "n_slots": len(slots), "cohorts": cohorts,
    }
    protocol_path.write_text(json.dumps(protocol, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"protocol": str(protocol_path), "slots": len(slots), "cohorts": cohorts}, indent=2))


if __name__ == "__main__":
    main()
