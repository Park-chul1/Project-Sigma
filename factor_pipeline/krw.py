"""Historical USD/KRW attribution. Only prior rows enter the rolling slopes.

Uses Sigma's centered response QR solver for blocks of past daily returns.
The H.10 panel is published weekly. Results are not tradable forecasts.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from .estimation import estimate_factor_returns
from .signals import make_scores


def inputs(panel):
    if panel.index.has_duplicates or not panel.index.is_monotonic_increasing:
        raise ValueError("Dates must be unique and ordered")
    if panel[["prior", "spot"]].le(0).any().any():
        raise ValueError("Invalid KRW level")
    for key in panel.filter(regex="_asof$"):
        dt = pd.to_datetime(panel[key])
        if (dt >= panel.index).any():
            raise ValueError(f"Same-day or future close in {key}")
    if "seoul_print_date" in panel and (pd.to_datetime(panel.seoul_print_date)>panel.index).any():
        raise ValueError("Future Korean flow")
    x = panel.copy()
    x["dollar"] = panel[["EUR", "GBP", "CAD", "CHF"]].mean(axis=1, skipna=False)
    x["asia"] = panel[["CNY", "TWD", "SGD"]].mean(axis=1, skipna=False)
    return x


def models(data):
    core = ["dollar", "asia"]
    groups = {"eur_only":["EUR"], "prior_fx":["CNY","JPY","EUR"],
              "dollar":["dollar"], "two":core, "plus_yen":core+["JPY"]}
    if "rate_gap" in data:
        groups["plus_gap"]=core+["rate_gap"]
    for name in ["risk", "us_rate", "chips", "market", "sox_spread", "sp500", "flow", "seoul_flow"]:
        if name in data:
            groups["plus_"+name] = core+[name]
    us = core+["risk","us_rate"]
    groups["us_macro"]=us
    if "chips" in data:
        groups["us_crsp"]=us+["chips"]
        groups["us_crsp_market"]=us+["market","chips"]
    groups["us_index"]=us+["sox_spread"]
    if "rate_gap" in data and "chips" in data:
        groups["five"]=core+["risk","rate_gap","chips"]
    if all(name in data for name in ["rate_gap","flow","chips"]):
        groups["six"]=core+["risk","rate_gap","chips","flow"]
        if "seoul_flow" in data:
            groups["six_seoul"]=groups["five"]+["seoul_flow"]
    return groups


def estimate(data, keys, window=126):
    """Scale by training windows, orthogonalize Asia after dollar, restore units."""
    if window<30 or len(data)<=window or not keys or "KRW" in keys or len(set(keys))!=len(keys):
        raise ValueError("Check window, input history, and factor labels")
    values=data[keys+["KRW"]].to_numpy(float)
    if not np.isfinite(values).all():
        raise ValueError("Model inputs must be complete")
    hist=np.lib.stride_tricks.sliding_window_view(values, window, axis=0)[:-1].swapaxes(1,2)
    x=hist[:,:,:-1].copy()
    y=hist[:,:,-1]
    today=values[window:,:-1].copy()
    if keys[:2]==["dollar","asia"]:
        centered = x[:,:,:2]-x[:,:,:2].mean(axis=1,keepdims=True)
        denom=np.sum(centered[:,:,0]**2,axis=1)
        if np.any(denom<=1e-14):
            raise ValueError("Dollar basket is constant")
        gamma=(centered[:,:,0]*centered[:,:,1]).sum(axis=1)/denom
        x[:,:,1]-=gamma[:,None]*x[:,:,0]
        today[:,1]-=gamma*today[:,0]
    mu=x.mean(axis=1)
    sd=x.std(axis=1)
    if np.any(sd<1e-12):
        raise ValueError(f"Constant factor in {keys}")
    z=(x-mu[:,None,:])/sd[:,None,:]
    if np.any(np.linalg.matrix_rank(z)<len(keys)):
        raise ValueError(f"Rank deficient model {keys}")
    slopes=estimate_factor_returns(z,y,min_names=window,ridge=0.,solver="qr")/sd
    if not np.isfinite(slopes).all():
        raise ArithmeticError("QR fit failed")
    intercept=y.mean(axis=1)-np.sum(slopes*mu,axis=1)
    # make_scores performs a dot product only. Its second argument is contemporaneous.
    fitted=intercept+make_scores(slopes[:,None,:],today)[:,0]
    out=data.iloc[window:][["prior","spot","KRW"]].copy()
    out["fit_bp"]=fitted
    out["error_bp"]=out.KRW-fitted
    ref=out.error_bp.shift(1).rolling(60)
    out["z"]=(out.error_bp-ref.mean())/ref.std(ddof=1).replace(0,np.nan)
    out["flag"]=out.z.abs().ge(2).astype("boolean").where(out.z.notna())
    if keys[:2]==["dollar","asia"]:
        out["asia_on_dollar"]=gamma
    for j,key in enumerate(keys):
        out[key+"_beta"]=slopes[:,j]
        out[key+"_won"]=slopes[:,j]*today[:,j]*out.prior/10000
    out["intercept_won"]=intercept*out.prior/10000
    out["fit_won"]=fitted*out.prior/10000
    out["residual_won"]=out.error_bp*out.prior/10000
    out["actual_won"]=out.spot-out.prior
    out["pnl_krw_mn_10m_usd"]=10*out.actual_won
    np.testing.assert_allclose(out.fit_won+out.residual_won,out.actual_won,atol=1e-8)
    np.testing.assert_allclose(out[[k+"_won" for k in keys]].sum(axis=1)+out.intercept_won,
                               out.fit_won,atol=1e-8)
    out["train_end"]=data.index[window-1:-1]
    return out


def paired_interval(base, errors, reps=2000, block=20):
    """Circular paired block bootstrap of the change in RMSE, conditional on fitted errors."""
    n=len(base)
    if n<2*block:
        return np.nan,np.nan
    rng=np.random.default_rng(20261212)
    starts=rng.integers(n,size=(reps,(n+block-1)//block))
    idx=(starts[:,:,None]+np.arange(block)).reshape(reps,-1)[:,:n]%n
    changes=np.sqrt(np.mean(errors[idx]**2,axis=1))-np.sqrt(np.mean(base[idx]**2,axis=1))
    return np.quantile(changes,[.025,.975])


def study(panel, window=126, start="2021-01-01", end="2025-12-31", bootstrap=True):
    """Compare on common dates. Each extension gets its own equally filtered baseline."""
    data=inputs(panel).loc[:end]
    groups=models(data)
    runs={}
    stats=[]
    skipped={}
    cache={}
    for name,keys in groups.items():
        full=data.dropna(subset=list(dict.fromkeys(keys+["KRW","dollar","asia"])))
        if len(full)<window+61:
            skipped[name]="insufficient eligible history"
            continue
        label=full.index.to_numpy().tobytes()
        if label not in cache:
            cache[label]=estimate(full,groups["two"],window)
        base=cache[label]
        trial=base if name=="two" else estimate(full,keys,window)
        dates=trial.loc[start:end].index[trial.loc[start:end].z.notna()]
        if not len(dates):
            skipped[name]="no evaluation rows"
            continue
        trial=trial.loc[dates]
        runs[name]=trial
        restricted=None
        if name in ("six","six_seoul"):
            restricted=estimate(full,groups["five"],window)
        for yr,piece in [("all",trial),*list(trial.groupby(trial.index.year))]:
            a=base.loc[piece.index,"error_bp"].to_numpy()
            b=piece.error_bp.to_numpy()
            ref=float(np.sqrt(np.mean(a*a)))
            rmse=float(np.sqrt(np.mean(b*b)))
            lo,hi=paired_interval(a,b) if bootstrap and yr=="all" else (np.nan,np.nan)
            inc={}
            if restricted is not None:
                r=restricted.loc[piece.index,"error_bp"].to_numpy()
                ref5=float(np.sqrt(np.mean(r*r)))
                low,high=paired_interval(r,b) if bootstrap and yr=="all" else (np.nan,np.nan)
                inc=dict(matched_five_bp=ref5,flow_delta_bp=rmse-ref5,flow_low=low,flow_high=high)
            stats.append(dict(model=name,period=str(yr),n=len(piece),start=piece.index[0].date(),
                              end=piece.index[-1].date(),rmse_bp=rmse,mae_bp=np.abs(b).mean(),
                              matched_two_bp=ref,delta_bp=rmse-ref,ci_low=lo,ci_high=hi,
                              flags=int(piece.flag.sum()),**inc))
    if "two" not in runs:
        raise ValueError("No baseline history")
    return runs,pd.DataFrame(stats),skipped


def clock_study(panel, window=126, start="2021-01-01", end="2025-12-31", bootstrap=True):
    """Isolate the local flow clock. Require identical estimation and test calendars."""
    data=inputs(panel).loc[:end]
    groups=models(data)
    names=["two","five","six","six_seoul"]
    if not all(n in groups for n in names):
        return {},pd.DataFrame()
    raw=data.dropna(subset=groups["six"]+["seoul_flow","KRW"])
    if len(raw)<window+61:
        return {},pd.DataFrame()
    daily={n:estimate(raw,groups[n],window).loc[start:end].dropna(subset=["z"]) for n in names}
    common=daily["two"].index
    for a in daily.values():
        common=common.intersection(a.index)
    if len(common)==0:
        return {},pd.DataFrame()
    daily={k:v.loc[common] for k,v in daily.items()}
    stats=[]
    for name,df in daily.items():
        for period,piece in [("all",df),*list(df.groupby(df.index.year))]:
            b=piece.error_bp.to_numpy()
            rmse=float(np.sqrt(np.mean(b**2)))
            row=dict(model=name,period=str(period),start=piece.index[0].date(),
                     end=piece.index[-1].date(),n=len(piece),rmse_bp=rmse,
                     mae_bp=np.abs(b).mean(),flags=int(piece.flag.sum()))
            for key in ["two","five","six"]:
                a=daily[key].loc[piece.index,"error_bp"].to_numpy()
                row["delta_"+key]=rmse-np.sqrt(np.mean(a**2))
                if period=="all" and bootstrap:
                    row["low_"+key],row["high_"+key]=paired_interval(a,b)
            stats.append(row)
    return daily,pd.DataFrame(stats)
