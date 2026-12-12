"""Residual-return reversals on adjacent H.10 marks; no assumption of executable fixes."""
from pathlib import Path
from math import erfc, sqrt
import argparse
import numpy as np
import pandas as pd


def hac(y, *xs, lag=10):
    """Fit on valid pairs. Keep zero scores for missing observations on original clock."""
    raw = np.column_stack([np.ones(len(y)), *xs])
    valid = np.isfinite(raw).all(axis=1) & np.isfinite(y)
    x = raw[valid]
    b = np.linalg.lstsq(x, y[valid], rcond=None)[0]
    scores = np.zeros_like(raw)
    scores[valid] = x*(y[valid]-x@b)[:, None]
    meat = scores.T@scores
    for k in range(1, lag+1):
        cross = scores[k:].T@scores[:-k]
        meat += (1-k/(lag+1))*(cross+cross.T)
    inv = np.linalg.inv(x.T@x)
    se = sqrt((inv@meat@inv)[-1,-1]*len(x)/(len(x)-len(b)))
    return dict(n=len(x),coef=b[-1],low=b[-1]-1.96*se,high=b[-1]+1.96*se,
                p=erfc(abs(b[-1]/se)/sqrt(2)))


def signed_move(z, move, lo, hi):
    return (-np.sign(z)*move).where((abs(z)>=lo)&(abs(z)<hi))


def placebo(t, reps=20000):
    """Randomize directions within entry weekday and year; preserve realized trading dates."""
    rng = np.random.default_rng(407)
    sims = np.zeros(reps)
    for _,g in t.groupby([t.entry.dt.year,t.entry.dt.weekday]):
        signs = rng.permuted(np.tile(g.position.to_numpy(),(reps,1)),axis=1)
        sims += signs@(g.position*g.gross).to_numpy()
    sims = sims/len(t)-2
    return dict(conditional_null_mean=sims.mean(),
                p_one_sided=(1+np.sum(sims>=t.net.mean()))/(1+reps))


def run(folder, panel, out):
    e=pd.read_csv(folder/'errors.csv',index_col=0,parse_dates=True)
    spot=pd.read_csv(panel/'normalized_fx.csv',index_col=0,parse_dates=True).DEXKOUS.dropna().loc['2021':'2025']
    r=spot.pct_change(fill_method=None)*1e4
    a=e.reindex(spot.index)
    assert a.OLS.count()==len(e)
    np.testing.assert_allclose(a.KRW.dropna(),r.loc[e.index],atol=1e-8)
    out.mkdir(parents=True,exist_ok=False)
    results=[]
    for key in a.filter(regex='^error_'):
        x=a[key]
        for h in range(1,11):
            future=x.shift(-h)
            results.append(dict(model=key,lag=h,correlation=x.corr(future),
                                **hac(future.to_numpy(),x.to_numpy())))
    stats=pd.DataFrame(results)
    stats.to_csv(out/'autocorrelation.csv',index=False)
    print(stats.query("model=='error_OLS' or lag==1").round(5).to_string(index=False))
    rows=[]
    z=a.OLS
    for key,x in [('error',a.error_OLS),('spot',r)]:
        for h in [1,2,3,4,5]:
            for lo,hi in [(0,1),(1,2),(2,3),(3,np.inf),(1,3)]:
                v=signed_move(z,x.shift(-h),lo,hi)
                vs=v.dropna()
                rows.append(dict(target=key,h=h,start=lo,end=hi,
                                 win=(vs>0).mean(),median=vs.median(),
                                 no_best=vs.drop(vs.idxmax()).mean(),**hac(v.to_numpy())))
    cond=pd.DataFrame(rows)
    cond.to_csv(out/'conditional.csv',index=False)
    print(cond.query('h==1 or (h==2 and start>=1 and end==3)').round(4).to_string(index=False))
    checks=[]
    for target in [a.error_OLS,r]:
        checks.append(dict(target=target.name,**hac(target.shift(-1).to_numpy(),
                                                    r.to_numpy(),a.error_OLS.to_numpy())))
    pd.DataFrame(checks).to_csv(out/'spot_control.csv',index=False)
    print(checks)
    mask=(abs(z)>=2)&(abs(z)<3)
    events=pd.DataFrame(dict(z=z,following_return=r.shift(-1),
                           reversal=-np.sign(z)*r.shift(-1),delayed=-np.sign(z)*r.shift(-2)))
    events[mask].to_csv(out/'two_sigma.csv')
    print(events[mask].groupby(events.index[mask].year).reversal.agg(['count','mean']))
    print('ex 2022',events[mask&(z.index.year!=2022)].reversal.mean())
    robust=[]
    day_gap=spot.index.to_series().shift(-1)-spot.index.to_series()
    for label,subset in [('all',mask),('no2022',mask&(z.index.year!=2022)),
                         ('one_calendar_day',mask&(day_gap.dt.days==1)),
                         ('early',mask&(z.index.year<=2023)),('late',mask&(z.index.year>=2024))]:
        for h in [1,2,3,5,10]:
            rev=-np.sign(z)*(spot.shift(-h)/spot-1)*1e4
            robust.append(dict(sample=label,h=h,**hac(rev.where(subset).to_numpy())))
    rb=pd.DataFrame(robust)
    rb.to_csv(out/'spot_robustness.csv',index=False)
    print(rb.query("sample=='all' or h==1").round(4).to_string(index=False))
    t=pd.read_csv(folder/'OLS_weekly.csv' ,parse_dates=['entry','exit'])
    np.testing.assert_allclose(t.gross,t.position.to_numpy()*r.loc[t.exit].to_numpy())
    w=dict(**placebo(t),net=t.net.mean(),excluding_2023=t.loc[t.entry.dt.year!=2023,'net'].mean(),
           without_best3=t.net.nsmallest(len(t)-3).mean(),without_best5=t.net.nsmallest(len(t)-5).mean(),
           tuesday=(t.entry.dt.weekday==1).sum(),tuesday_net=t.loc[t.entry.dt.weekday==1,'net'].mean())
    print(w)
    pd.DataFrame([w]).to_csv(out/'weekly.csv',index=False)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--folder',type=Path,default=Path('reports/krw/robust_v2'))
    p.add_argument('--panel',type=Path,default=Path('../sigma-data/data/fx/derived/main-release'))
    p.add_argument('--out',type=Path,default=Path('reports/krw/reversal'))
    run(**vars(p.parse_args()))
