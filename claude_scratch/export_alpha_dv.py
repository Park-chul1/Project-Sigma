"""Export model alpha and liquidity for 2024-2025 so threshold/cost scenarios can be re-run.

Run from the project root with the project's venv:
    .venv/bin/python claude_scratch/export_alpha_dv.py

Writes into claude_scratch/out/ (nothing in data/ or the repo code is modified):
    alpha_2024_2025.npy   float32 [T_sel, N]   alpha = X[t] @ f_pred[t]  (same as backtest)
    alpha_dates.csv       signal dates for the rows above
    liquidity_2024_2025.csv.gz  date, ticker, dollar_volume (+ bid/ask spread if columns exist)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from factor_pipeline.signals import predict_factor_returns  # noqa: E402

D = ROOT / "data" / "processed_crsp"
OUT = ROOT / "claude_scratch" / "out"
OUT.mkdir(parents=True, exist_ok=True)

dates = pd.to_datetime(pd.read_csv(D / "dates.csv")["date"])
f = np.load(D / "factor_returns.npy")
X = np.load(D / "X.npy", mmap_mode="r")
f_pred = predict_factor_returns(f, method="ewma", lookback=20, ewma_halflife=20.0, min_periods=5)

sel = np.flatnonzero((dates >= "2024-01-01") & (dates <= "2025-12-31"))
alpha = np.full((len(sel), X.shape[1]), np.nan, dtype=np.float32)
for j, t in enumerate(sel):
    if not np.isfinite(f_pred[t]).any():
        continue
    xt = np.nan_to_num(np.asarray(X[t], dtype=float), nan=0.0)
    alpha[j] = xt @ np.nan_to_num(f_pred[t], nan=0.0)
np.save(OUT / "alpha_2024_2025.npy", alpha)
pd.DataFrame({"date": dates[sel].dt.strftime("%Y-%m-%d")}).to_csv(OUT / "alpha_dates.csv", index=False)
print("alpha", alpha.shape)

bars_path = D / "daily_bars.parquet"
cols = set(pq.ParquetFile(bars_path).schema_arrow.names)
print("daily_bars columns:", sorted(cols))
want = ["date", "ticker"] + [c for c in ["dollar_volume", "raw_close", "raw_volume", "close", "volume",
                                         "bid", "ask", "bidlo", "askhi", "dlybid", "dlyask"] if c in cols]
bars = pd.read_parquet(bars_path, columns=want)
bars["date"] = pd.to_datetime(bars["date"])
bars = bars[(bars["date"] >= "2023-12-01") & (bars["date"] <= "2025-12-31")]
if "dollar_volume" not in bars:
    px = bars["raw_close"] if "raw_close" in bars else bars["close"]
    vol = bars["raw_volume"] if "raw_volume" in bars else bars["volume"]
    bars["dollar_volume"] = px * vol
out = bars[["date", "ticker", "dollar_volume"]].copy()
for b, a in [("bid", "ask"), ("dlybid", "dlyask")]:
    if b in bars and a in bars:
        mid = (bars[b] + bars[a]) / 2
        out["spread_bps"] = ((bars[a] - bars[b]) / mid * 1e4).where(mid > 0)
        break
out["date"] = out["date"].dt.strftime("%Y-%m-%d")
out.to_csv(OUT / "liquidity_2024_2025.csv.gz", index=False)
print("liquidity rows", len(out), "spread column:", "spread_bps" in out)
