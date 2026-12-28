"""Apply frozen entry-only option selection, then account for unchanged contracts.

Exploratory EOD-quote marks; no live orders and no selection by exit availability.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent / "option_backtest_2025"
PROTOCOL_HASH = "30d2cecf31c516276653c1cd7c78daccbe4aed5dab3d36b8b0cd8c62850a3ae4"
META = ["strike_price", "contract_size", "ss_flag", "cfadj", "am_settlement"]
NUMERIC = ["secid", "optionid", "strike_price", "best_bid", "best_offer", "contract_size", "ss_flag", "cfadj", "am_settlement"]
FEES = [0.0, .65, 1.0, 2.0]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    table = pd.read_csv(path, dtype={"security": str})
    for col in ["signal_date", "entry_date", "exit_date", "expiry_min", "expiry_max", "date", "exdate"]:
        if col in table:
            table[col] = pd.to_datetime(table[col], errors="coerce")
    for col in NUMERIC:
        if col in table:
            table[col] = pd.to_numeric(table[col], errors="coerce")
    if "cp_flag" in table:
        table["cp_flag"] = table.cp_flag.astype(str).str.upper()
    return table


def protocol_check():
    path = OUT / "frozen_protocol_v3.json"
    if digest(path) != PROTOCOL_HASH:
        raise ValueError("Frozen protocol changed")
    return path


def quote_valid(frame, entry):
    return (np.isfinite(frame.best_bid) & np.isfinite(frame.best_offer)
            & frame.best_bid.ge(0) & frame.best_offer.ge(frame.best_bid)
            & (frame.best_offer.gt(0) if entry else frame.best_offer.ge(0)))


def choose_pair(chain, reference):
    """Use entry rows alone; no exit tables accepted by this function."""
    good = quote_valid(chain, entry=True)
    good &= chain.contract_size.eq(100) & chain.ss_flag.eq(0)
    good &= chain.strike_price.gt(0) & np.isfinite(chain.strike_price)
    good &= chain.cfadj.gt(0) & np.isfinite(chain.cfadj)
    good &= np.isfinite(chain.am_settlement) & np.isfinite(chain.optionid)
    good &= chain.cp_flag.isin(["C", "P"]) & chain.exdate.notna()
    chain = chain.loc[good].copy()
    pairs = []
    for key, group in chain.groupby(["exdate", "strike_price", "am_settlement", "cfadj"], dropna=False):
        calls = group.loc[group.cp_flag.eq("C")].sort_values("optionid")
        puts = group.loc[group.cp_flag.eq("P")].sort_values("optionid")
        if calls.empty or puts.empty:
            continue
        call, put = calls.iloc[0], puts.iloc[0]
        pairs.append((key[0], abs(float(key[1]) / 1000 - reference), float(key[1]),
                      int(call.optionid), int(put.optionid), call, put))
    if not pairs:
        return None
    return sorted(pairs, key=lambda p: p[:5])[0][-2:]


def select():
    protocol_path = protocol_check()
    slots = read(OUT / "mapped_slots.csv")
    frozen = read(OUT / "frozen_cohort_slots.csv")
    if slots.duplicated(["cohort", "security"]).any():
        raise ValueError("Duplicate mapped slot")
    if set(zip(slots.cohort, slots.security)) != set(zip(frozen.cohort, frozen.security)):
        raise ValueError("Mapping changed original fixed slots")
    # Reapply the authoritative frozen dates, prices/features and ranks.
    mapping_fields = ["cohort", "security", "secid", "mapping_status", "signal_raw_close", "signal_stock_cfadj", "entry_stock_cfadj"]
    slots = frozen.merge(slots[mapping_fields], on=["cohort", "security"], validate="one_to_one")
    quotes = read(OUT / "entry_option_quotes.csv")
    if quotes.duplicated(["cohort", "security", "optionid", "date"]).any():
        raise ValueError("Duplicate entry option quote")
    chosen, requests = [], []
    for _, row in slots.sort_values(["cohort", "rank"]).iterrows():
        rec = row.to_dict()
        rec["status"] = "unfilled_mapping"
        if pd.isna(row.secid):
            chosen.append(rec)
            continue
        spot = pd.to_numeric(pd.Series([row.signal_raw_close]), errors="coerce").iloc[0]
        if not np.isfinite(spot) or spot <= 0:
            rec["status"] = "unfilled_signal_reference"
            chosen.append(rec)
            continue
        factors = np.array([row.signal_stock_cfadj, row.entry_stock_cfadj], dtype=float)
        if not np.isfinite(factors).all() or (factors <= 0).any() or not np.isclose(factors[0], factors[1], rtol=1e-10, atol=0):
            rec["status"] = "unfilled_reference_adjustment"
            chosen.append(rec)
            continue
        chain = quotes.loc[quotes.cohort.eq(row.cohort) & quotes.security.eq(row.security)
                           & quotes.secid.eq(row.secid) & quotes.date.eq(row.entry_date)
                           & quotes.exdate.ge(row.expiry_min) & quotes.exdate.le(row.expiry_max)]
        pair = choose_pair(chain, float(spot))
        if pair is None:
            rec["status"] = "unfilled_no_valid_standard_pair"
            chosen.append(rec)
            continue
        rec["status"] = "entered_waiting_exit"
        call, put = pair
        rec["entry_premium_usd"] = 100 * (float(call.best_offer) + float(put.best_offer))
        rec["strike_usd"] = float(call.strike_price) / 1000
        rec["expiry"] = call.exdate
        rec["signal_reference_moneyness"] = rec["strike_usd"] / float(spot)
        for name, leg in [("call", call), ("put", put)]:
            for col in NUMERIC + ["cp_flag", "exdate", "root", "suffix", "last_date"]:
                if col in leg:
                    rec[f"entry_{name}_{col}"] = leg[col]
            requests.append({"cohort": row.cohort, "security": row.security, "secid": int(row.secid),
                             "leg": name, "optionid": int(leg.optionid), "entry_date": row.entry_date,
                             "exit_date": row.exit_date})
        chosen.append(rec)
    pd.DataFrame(chosen).to_csv(OUT / "selected_contracts.csv", index=False)
    pd.DataFrame(requests, columns=["cohort", "security", "secid", "leg", "optionid", "entry_date", "exit_date"]).to_csv(OUT / "option_path_requests.csv", index=False)
    manifest = {"active_protocol": str(protocol_path), "protocol_sha256": PROTOCOL_HASH,
                "selected_at_utc": datetime.now(timezone.utc).isoformat(),
                "selection_engine_sha256": digest(Path(__file__)),
                "input_sha256": {name: digest(OUT / name) for name in ["mapped_slots.csv", "entry_option_quotes.csv", "frozen_cohort_slots.csv"]},
                "selected_contracts_sha256": digest(OUT / "selected_contracts.csv"),
                "status_counts": pd.DataFrame(chosen).status.value_counts().to_dict(),
                "outcome_data_used_for_selection": False}
    (OUT / "selection_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


def inspect_leg(row, name, path):
    optionid = row[f"entry_{name}_optionid"]
    rows = path.loc[path.optionid.eq(optionid) & path.secid.eq(row.secid)
                    & path.date.ge(row.entry_date) & path.date.le(row.exit_date)]
    if rows.duplicated(["optionid", "date"]).any():
        return None, f"{name}_duplicate_path_quote"
    if rows.empty:
        return None, f"{name}_missing_path"
    # Do not silently compute a different contract after a split or deliverable change.
    for col in META:
        values = pd.to_numeric(rows[col], errors="coerce").to_numpy(float)
        initial = float(row[f"entry_{name}_{col}"])
        if not np.isfinite(values).all() or not np.isclose(values, initial, rtol=1e-10, atol=0).all():
            return None, f"{name}_unresolved_change_{col}"
    expiry = pd.Timestamp(row[f"entry_{name}_exdate"])
    if rows.exdate.isna().any() or not rows.exdate.eq(expiry).all():
        return None, f"{name}_unresolved_change_exdate"
    if not rows.cp_flag.eq(row[f"entry_{name}_cp_flag"]).all():
        return None, f"{name}_unresolved_change_cp_flag"
    end = rows.loc[rows.date.eq(row.exit_date)]
    if len(end) != 1:
        return None, f"{name}_missing_exit"
    if not bool(quote_valid(end, entry=False).iloc[0]):
        return None, f"{name}_invalid_exit_quote"
    return end.iloc[0], None


def finite_summary(values):
    arr = np.array(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if not len(arr):
        return {"n": 0, "mean": None, "median": None, "positive_fraction": None, "minimum": None, "maximum": None}
    return {"n": len(arr), "mean": float(arr.mean()), "median": float(np.median(arr)),
            "positive_fraction": float((arr > 0).mean()), "minimum": float(arr.min()), "maximum": float(arr.max()),
            "sd": float(arr.std(ddof=1)) if len(arr) > 1 else None}


def summarize():
    protocol_check()
    manifest = json.loads((OUT / "selection_manifest.json").read_text())
    if digest(OUT / "selected_contracts.csv") != manifest["selected_contracts_sha256"]:
        raise ValueError("Entry selection changed after freezing selected contracts")
    selected = read(OUT / "selected_contracts.csv")
    path = read(OUT / "selected_option_path.csv")
    results = []
    for _, row in selected.iterrows():
        rec = row.to_dict()
        if not row.status.startswith("entered"):
            rec["final_status"] = row.status
            results.append(rec)
            continue
        call, call_error = inspect_leg(row, "call", path)
        put, put_error = inspect_leg(row, "put", path)
        if call_error or put_error:
            rec["final_status"] = "entered_unresolved"
            rec["unresolved_reason"] = "; ".join(x for x in [call_error, put_error] if x)
            results.append(rec)
            continue
        rec["final_status"] = "entered_observed"
        rec["exit_premium_usd"] = 100 * (float(call.best_bid) + float(put.best_bid))
        rec["gross_premium_roi"] = rec["exit_premium_usd"] / rec["entry_premium_usd"] - 1
        for name, leg in [("call", call), ("put", put)]:
            for col in NUMERIC + ["cp_flag", "exdate", "root", "suffix", "last_date"]:
                if col in leg:
                    rec[f"exit_{name}_{col}"] = leg[col]
        results.append(rec)
    trades = pd.DataFrame(results)
    for column in ["entry_premium_usd", "exit_premium_usd", "gross_premium_roi"]:
        if column not in trades:
            trades[column] = np.nan
    trades.to_csv(OUT / "trade_outcomes.csv", index=False)
    cohort_results = []
    fee_summaries = []
    known = trades.final_status.eq("entered_observed")
    unknown = trades.final_status.eq("entered_unresolved")
    for fee in FEES:
        evaluated = trades.copy()
        evaluated["cash_roi"] = np.nan
        evaluated["premium_net_roi"] = np.nan
        if "exit_premium_usd" in evaluated:
            evaluated.loc[known, "cash_roi"] = ((evaluated.loc[known, "exit_premium_usd"] - 2 * fee)
                                                / (evaluated.loc[known, "entry_premium_usd"] + 2 * fee) - 1)
            evaluated.loc[known, "premium_net_roi"] = ((evaluated.loc[known, "exit_premium_usd"]
                                                        - evaluated.loc[known, "entry_premium_usd"] - 4 * fee)
                                                       / evaluated.loc[known, "entry_premium_usd"])
        evaluated.loc[~(known | unknown), "cash_roi"] = 0
        evaluated["zero_exit_stress_cash_roi"] = evaluated.cash_roi
        evaluated.loc[unknown, "zero_exit_stress_cash_roi"] = (-2 * fee / (evaluated.loc[unknown, "entry_premium_usd"] + 2 * fee) - 1)
        cohort_rows = []
        for cohort, group in evaluated.groupby("cohort", sort=True):
            n_unknown = int(group.final_status.eq("entered_unresolved").sum())
            if len(group) != 10:
                raise ValueError("Cohort denominator changed from ten original slots")
            cohort_rows.append({"cohort": int(cohort), "fee_usd_per_contract_per_leg_per_side": fee,
                                "signal_date": str(group.signal_date.iloc[0].date()), "entry_date": str(group.entry_date.iloc[0].date()),
                                "exit_date": str(group.exit_date.iloc[0].date()),
                                "n_filled": int(group.final_status.str.startswith("entered").sum()),
                                "n_known": int(group.final_status.eq("entered_observed").sum()),
                                "n_unknown": n_unknown, "n_cash": int(group.final_status.str.startswith("unfilled").sum()),
                                "fixed_cash_slot_cohort_roi": float(group.cash_roi.sum() / 10) if n_unknown == 0 else None,
                                "known_pnl_contribution_per_ten_slots": float(group.cash_roi.fillna(0).sum() / 10),
                                "zero_exit_stress_cohort_roi": float(group.zero_exit_stress_cash_roi.sum() / 10)})
        cohorts = pd.DataFrame(cohort_rows)
        if (pd.to_datetime(cohorts.exit_date).iloc[:-1].to_numpy() > pd.to_datetime(cohorts.entry_date).iloc[1:].to_numpy()).any():
            raise ValueError("Overlapping cohorts cannot be compounded by this engine")
        exact_available = not unknown.any() and cohorts.fixed_cash_slot_cohort_roi.notna().all()
        fee_summaries.append({"fee_usd_per_contract_per_leg_per_side": fee,
                              "round_trip_fee_usd_per_straddle": 4 * fee,
                              "known_trade_self_financing_cash_roi": finite_summary(evaluated.loc[known, "cash_roi"]),
                              "known_trade_premium_normalized_net_roi": finite_summary(evaluated.loc[known, "premium_net_roi"]),
                              "fully_observed_cohort_roi_only": finite_summary(cohorts.fixed_cash_slot_cohort_roi),
                              "exact_all_cohort_mean_roi": float(cohorts.fixed_cash_slot_cohort_roi.mean()) if exact_available else None,
                              "exact_sequential_compounded_cohort_return": float((1 + cohorts.fixed_cash_slot_cohort_roi).prod() - 1) if exact_available else None,
                              "all_cohort_mean_zero_value_exit_stress_roi": float(cohorts.zero_exit_stress_cohort_roi.mean()),
                              "sequential_compounded_zero_value_exit_stress_return": float((1 + cohorts.zero_exit_stress_cohort_roi).prod() - 1),
                              "unknown_position_upside_bound": "unbounded" if unknown.any() else None})
        cohort_results.extend(cohort_rows)
        evaluated[["cohort", "security", "symbol", "final_status", "cash_roi", "premium_net_roi", "zero_exit_stress_cash_roi"]].to_csv(OUT / f"returns_fee_{fee:g}.csv", index=False)
    pd.DataFrame(cohort_results).to_csv(OUT / "cohort_returns.csv", index=False)
    summary = {"status": "EXPLORATORY_OPTION_EOD_QUOTE_MARKS_NOT_EXECUTION_VALIDATED",
               "protocol_sha256": PROTOCOL_HASH, "protocol": "frozen_protocol_v3.json",
               "input_sha256": {name: digest(OUT / name) for name in ["selected_contracts.csv", "selected_option_path.csv"]},
               "n_cohorts": int(trades.cohort.nunique()), "n_original_slots": len(trades),
               "n_filled": int((known | unknown).sum()), "n_known_outcomes": int(known.sum()),
               "n_unresolved_outcomes": int(unknown.sum()), "n_unfilled_cash_slots": int((~(known | unknown)).sum()),
               "final_status_counts": trades.final_status.value_counts().to_dict(),
               "unresolved_reason_counts": trades.loc[unknown, "unresolved_reason"].value_counts().to_dict() if unknown.any() else {},
               "fee_scenarios": fee_summaries,
               "limits": ["This is a newly designed strategy on previously inspected 2025 research data; not final unseen validation.",
                          "Small cohort counts and repeated underlyings create substantial uncertainty; mean returns are sample averages, not forecasts.",
                          "Source option bid/ask marks do not guarantee simultaneous fills or available size.",
                          "Signal-close-near-ATM strike can be away from ATM by actual next-session entry; no entry-close hindsight used.",
                          "Original 54% volatility expansion frequency is neither this strategy's win rate nor its payoff forecast.",
                          "Fractional contracts, immediate same-close cash reuse, zero cash interest and no market impact are assumptions.",
                          "Transaction fees are scenario assumptions. Quoted spreads are already reflected by ask entry and bid exit.",
                          "No prices are substituted for unknown exits; zero-value-exit stress is separately labeled."]}
    (OUT / "option_backtest_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["select", "summarize"])
    args = parser.parse_args()
    select() if args.mode == "select" else summarize()
