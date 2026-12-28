from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from factor_pipeline.universe import WRDS_SOURCE, build_nasdaq_membership_mask, exclude_bottom_market_cap, validate_wrds_source


def ratio(x: np.ndarray) -> float:
    return float(np.isfinite(x).mean()) if x.size else 0.0


def _validate_identity_and_policy(out: Path, shape: tuple[int, int, int]) -> list[str]:
    """Verify CRSP provenance and the row/column identities of saved arrays."""
    errors: list[str] = []
    summary = json.loads((out / "pipeline_summary.json").read_text())
    if summary.get("data_policy", {}).get("source") != WRDS_SOURCE:
        errors.append("pipeline summary does not identify CRSP/WRDS inputs")
    metadata = pd.read_csv(out / "tickers.csv", dtype={"ticker": str, "symbol": str})
    membership = pd.read_parquet(out / "nasdaq_membership.parquet")
    bars = pd.read_parquet(out / "daily_bars.parquet")
    for frame, label in [(metadata, "security metadata"), (membership, "NASDAQ membership"), (bars, "daily bars")]:
        validate_wrds_source(frame, label)
        if "ticker" not in frame or frame["ticker"].isna().any():
            raise ValueError(f"{label} requires nonmissing PERMNO identifiers in ticker")
        frame["ticker"] = frame["ticker"].astype(str)
        if not frame["ticker"].str.fullmatch(r"[1-9]\d*").all():
            raise ValueError(f"{label} ticker must contain canonical CRSP PERMNO identifiers")
    tickers = metadata["ticker"].tolist()
    if len(tickers) != shape[1] or metadata["ticker"].duplicated().any():
        errors.append("tickers.csv must contain one unique PERMNO per X security column")
    dates_frame = pd.read_csv(out / "dates.csv")
    if "date" not in dates_frame:
        raise ValueError("dates.csv is missing date")
    dates = pd.DatetimeIndex(pd.to_datetime(dates_frame["date"], errors="raise"))
    if dates.hasnans or dates.has_duplicates or not dates.is_monotonic_increasing or not dates.equals(dates.normalize()):
        errors.append("dates.csv must contain strictly increasing, nonmissing daily dates")
    if len(dates) != shape[0]:
        errors.append("dates.csv length does not match X time dimension")
    if "date" not in bars or "market_cap" not in bars:
        raise ValueError("daily bars require date and point-in-time market_cap")
    bars["date"] = pd.to_datetime(bars["date"], errors="raise").dt.normalize()
    if bars["date"].isna().any() or bars.duplicated(["date", "ticker"]).any():
        errors.append("daily bars require one nonmissing observation per date and PERMNO")
    if not set(bars["ticker"]).issubset(set(tickers)):
        errors.append("daily bars contain PERMNOs absent from tickers.csv")
    if set(bars["date"]) != set(dates):
        errors.append("daily bar dates do not match dates.csv")
    if not set(tickers).issubset(set(membership["ticker"])):
        errors.append("NASDAQ membership does not cover all model PERMNOs")
    masks = {}
    for name in ["tradable_mask", "terminal_return_mask"]:
        mask = np.load(out / f"{name}.npy", mmap_mode="r")
        if mask.shape != shape[:2] or mask.dtype != np.dtype(bool):
            errors.append(f"{name} must be a boolean date-by-PERMNO array aligned to X")
        masks[name] = mask
    if not errors:
        caps = bars.pivot(index="date", columns="ticker", values="market_cap")
        members = build_nasdaq_membership_mask(membership, dates, tickers)
        policy = exclude_bottom_market_cap(caps, members).to_numpy(dtype=bool)
        if (masks["tradable_mask"] & ~policy).any():
            errors.append("tradable_mask violates historical NASDAQ membership or the bottom-20% market-cap exclusion")
    return errors


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Validate CRSP/WRDS factor pipeline outputs and security alignment")
    p.add_argument("out_dir", help="Output directory, e.g. data/processed_crsp")
    p.add_argument("--min-x-finite", type=float, default=0.95, help="Expected after neutral fill; lower if --no-fill-missing-exposures was used")
    p.add_argument("--min-r-finite", type=float, default=0.50)
    p.add_argument("--min-finite-factor-returns", type=float, default=0.10)
    args = p.parse_args(argv)

    out = Path(args.out_dir)
    required = [
        "X.npy", "r.npy", "factor_returns.npy", "factor_names.csv", "pipeline_summary.json",
        "factor_diagnostics_preprocessed.csv", "dates.csv", "tickers.csv", "daily_bars.parquet",
        "nasdaq_membership.parquet", "tradable_mask.npy", "terminal_return_mask.npy",
    ]
    missing = [name for name in required if not (out / name).exists()]
    if missing:
        print("FAIL missing files:", missing)
        return 1

    try:
        X = np.load(out / "X.npy", mmap_mode="r")
        r = np.load(out / "r.npy", mmap_mode="r")
        f = np.load(out / "factor_returns.npy", mmap_mode="r")
        names = pd.read_csv(out / "factor_names.csv")
        diag = pd.read_csv(out / "factor_diagnostics_preprocessed.csv")
    except (OSError, ValueError) as exc:
        print(f"FAIL cannot read outputs: {exc}")
        return 1

    print("X shape:", X.shape, "finite:", ratio(X))
    print("r shape:", r.shape, "finite:", ratio(r))
    print("factor_returns shape:", f.shape, "finite:", ratio(f))
    if "kept" in diag:
        print("kept factors:", len(names), "dropped:", int((~diag["kept"].astype(bool)).sum()))

    ok = True
    if X.ndim != 3 or r.ndim != 2 or f.ndim != 2:
        print("FAIL invalid array rank")
        return 1
    if any(size == 0 for size in X.shape):
        print("FAIL empty model dimensions")
        return 1
    if X.shape[:2] != r.shape:
        print("FAIL X and r shape mismatch")
        ok = False
    if X.shape[2] != len(names) or f.shape[1] != len(names):
        print("FAIL factor_names length mismatch")
        ok = False
    if f.shape[0] != X.shape[0]:
        print("FAIL factor_returns time dimension does not match X")
        ok = False
    if "factor" not in names or names["factor"].isna().any() or names["factor"].duplicated().any():
        print("FAIL factor_names.csv requires unique nonmissing factor names")
        ok = False
    try:
        for error in _validate_identity_and_policy(out, X.shape):
            print(f"FAIL {error}")
            ok = False
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        print(f"FAIL invalid CRSP provenance or alignment: {exc}")
        ok = False
    if ratio(X) < args.min_x_finite:
        print(f"FAIL X finite ratio below threshold {args.min_x_finite}")
        ok = False
    if ratio(r) < args.min_r_finite:
        print(f"FAIL r finite ratio below threshold {args.min_r_finite}")
        ok = False
    if ratio(f) < args.min_finite_factor_returns:
        print(f"FAIL factor return finite ratio below threshold {args.min_finite_factor_returns}")
        ok = False

    # Show weakest kept factors for quick debugging.
    cols = ["factor", "kept", "raw_finite_ratio", "processed_finite_ratio", "finite_dates"]
    if not set(cols).issubset(diag):
        print("FAIL preprocessing diagnostics missing required columns")
        ok = False
    elif not diag.empty:
        print("\nLowest processed coverage:")
        print(diag[cols].sort_values("processed_finite_ratio").head(10).to_string(index=False))

    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
