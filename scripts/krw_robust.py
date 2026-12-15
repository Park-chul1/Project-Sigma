"""Matched historical USD/KRW attribution and hypothetical delayed spot trades.
From Project-Sigma: python scripts/krw_robust.py --out reports/krw/robust
"""
from pathlib import Path
import argparse
import hashlib
import json
import sys
from statistics import NormalDist
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from factor_pipeline.krw import inputs, models, paired_interval


def student(x, y, nu):
    # Gaussian scale mixture EM with fixed degrees of freedom, including intercept.
    beta = np.linalg.lstsq(x, y, rcond=None)[0]
    s2 = max(np.mean((y-x@beta)**2), 1e-10)
    for _ in range(200):
        w = (nu+1)/(nu+(y-x@beta)**2/s2)
        sw = np.sqrt(w)
        b = np.linalg.lstsq(x*sw[:, None], y*sw, rcond=None)[0]
        v = max(np.mean(w*(y-x@b)**2), 1e-10)
        if max(np.max(abs(b-beta)), abs(v-s2)/s2) < 1e-7:
            return b
        beta, s2 = b, v
    raise ArithmeticError("Student-t did not converge")


def kalman_batch(x, y, ratios):
    # Diffuse initial state in a fixed standardized basis within each window.
    # R=1 is a choice of units: only covariance ratios affect the gains.
    n, k = x.shape
    eye = np.eye(k)
    p = np.repeat((1e5*eye)[None], len(ratios), axis=0)
    b = np.zeros((len(ratios), k))
    q = np.array(ratios)[:, None, None] * eye
    for j in range(n):
        p += q
        px = p @ x[j]
        gain = px / (1 + px@x[j])[:, None]
        b += gain * (y[j]-b@x[j])[:, None]
        p -= gain[:, :, None]*px[:, None, :]
    return b


def fits(panel, window=126, *, return_betas=False):
    """Optionally return dollar-basket slopes in bp per bp after removing USD exposure from Asia."""
    data = inputs(panel)
    keys = models(data)['six_seoul']
    raw = data.dropna(subset=keys+['flow','KRW'])
    a = raw[keys].to_numpy(float)
    y = raw.KRW.to_numpy()
    rows = []
    dollar_betas = []
    baseline_errors=[]
    good = np.ones(len(y),dtype=bool)
    ratios = [0.0001,0.001,0.01]
    for i in range(window,len(y)):
        block = a[i-window:i+1].copy()
        hist = block[:-1]
        u = hist[:,0]-hist[:,0].mean()
        block[:,1] -= block[:,0]*(u@hist[:,1])/(u@u)
        scales = hist.std(axis=0)
        z = (block-hist.mean(axis=0))/scales
        x = np.column_stack([np.ones(window+1),z])
        past = y[i-window:i]
        train, today = x[:-1], x[-1]
        coef = {'OLS':np.linalg.lstsq(train,past,rcond=None)[0]}
        # Censor only flags already observed before this regression.
        keep=good[i-window:i]
        coef['TrimOLS']=np.linalg.lstsq(train[keep],past[keep],rcond=None)[0]
        residual=y[i]-today@coef['OLS']
        if len(baseline_errors)>=60:
            recent=np.array(baseline_errors[-60:])
            good[i]=abs(residual-recent.mean())<3*recent.std(ddof=1)
        baseline_errors.append(residual)
        for nu in (3,5,10):
            coef[f'T{nu}'] = student(train,past,nu)
        for q,v in zip(ratios, kalman_batch(train,past,ratios)):
            coef[f'K{q}'] = v
        rows.append({key: today @ b for key, b in coef.items()})
        if return_betas:
            # Column 0 is the intercept. The return series and USD basket are both in bp.
            dollar_betas.append({key: b[1] / scales[0] for key, b in coef.items()})
    dates = raw.index[window:]
    result = pd.DataFrame(rows, index=dates), raw.KRW.iloc[window:]
    if return_betas:
        return (*result, pd.DataFrame(dollar_betas, index=dates))
    return result


def score(y, e):
    return dict(n=len(e),R2=100*(1-np.sum(e**2)/np.sum((y-y.mean())**2)),
                RMSE=np.sqrt(np.mean(e**2)),MAE=np.mean(abs(e)),
                median=np.median(abs(e)),p95=np.quantile(abs(e),.95))


def zscores(errors):
    r = errors.shift().rolling(60)
    return (errors-r.mean())/r.std()


def central_test(obs, reps=5000):
    # Parametric MC under iid Gaussian errors, including rolling standardization,
    # overlapping windows and the same |z|<3 selection in every replication.
    cdf = NormalDist().cdf
    grid = np.arange(-2.95,3,.05)
    target = np.array([(cdf(t)-cdf(-3))/(cdf(3)-cdf(-3)) for t in grid])
    def stat(v):
        core = np.sort(v[abs(v)<3])
        return np.max(abs(np.searchsorted(core,grid)/len(core)-target)),len(v)-len(core)
    rng = np.random.default_rng(1406)
    tests = []
    for i in range(0,reps,100):
        g = rng.normal(size=(min(100,reps-i),len(obs)+60))
        def rolling_sum(x):
            s = np.cumsum(x,axis=1)
            return s[:,59:-1]-np.pad(s[:,:-61],((0,0),(1,0)))
        m = rolling_sum(g)/60
        sd = np.sqrt((rolling_sum(g*g)-60*m*m)/59)
        tests.extend(stat(z) for z in (g[:,60:]-m)/sd)
    d,n = stat(obs)
    null = np.array(tests)
    return {'core_distance':float(d),'core_p':float((1+(null[:,0]>=d).sum())/(1+reps)),
            'tails':n,'expected_tails':float(null[:,1].mean()),
            'tail_p':float((1+(null[:,1]>=n).sum())/(1+reps))}


def simulate(z, spot, timing, cost=2., low=1., high=3., trend=False):
    # The H.10 clock is approximate. For holidays postpone the release proxy
    # to the next quoted US day. Never use a mark dated after 2025.
    if timing=='weekly':
        z = z.groupby(z.index.to_period('W-FRI')).tail(1)
        mon = z.index + pd.to_timedelta(7-z.index.weekday,unit='D')
        start = spot.index.searchsorted(mon)+1
    else:
        start = spot.index.searchsorted(z.index,side='right')
    ok = (start+1<len(spot)) & (abs(z)>=low) & (abs(z)<high)
    start = start[ok]
    s = z[ok]
    pos = np.sign(s.to_numpy())*(1 if trend else -1)
    gross = pos*1e4*(spot.to_numpy()[start+1]/spot.to_numpy()[start]-1)
    events = pd.DataFrame(dict(entry=spot.index[start],exit=spot.index[start+1],
                               z=s,position=pos,gross=gross,net=gross-cost),index=s.index)
    if len(events)>1:
        assert (events.entry>events.index).all() and events.entry.is_unique
    return events


def mean_interval(v):
    rng = np.random.default_rng(750)
    n=len(v)
    if n<20:
        return np.nan,np.nan
    idx=(rng.integers(n,size=(5000,(n+9)//10,1))+np.arange(10)).reshape(5000,-1)[:,:n]%n
    return np.quantile(v[idx].mean(1),[.025,.975])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--panel',type=Path,default=Path('../sigma-data/data/fx/derived/main-release'))
    parser.add_argument('--reference', type=Path,
                        default=Path('reports/krw/main-release/matched_six_seoul.csv'),
                        help='Matched rolling QR output from run_krw.py')
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    src=args.panel/'aligned.csv'
    assert hashlib.sha256(src.read_bytes()).hexdigest()==json.loads((args.panel/'manifest.json').read_text())['panel_sha256']
    panel = pd.read_csv(src,index_col='date',parse_dates=True).loc[:'2025']
    spot = pd.read_csv(args.panel/'normalized_fx.csv',index_col='date',parse_dates=True).DEXKOUS.dropna().loc[:'2025']
    pred,y,betas = fits(panel, return_betas=True)
    err = pred.rsub(y,axis=0)
    z = zscores(err).loc['2021':]
    err = err.loc[z.index]
    y = y.loc[z.index]
    ref = pd.read_csv(args.reference,index_col='date',parse_dates=True)
    assert ref.index.equals(y.index)
    np.testing.assert_allclose(ref.error_bp,err.OLS,atol=1e-8)
    np.testing.assert_allclose(ref.z,z.OLS,atol=1e-8)
    betas = betas.loc[y.index]
    np.testing.assert_allclose(ref.dollar_beta,betas.OLS,atol=1e-8)
    out=args.out
    out.mkdir(exist_ok=False,parents=True)
    z.join(err.add_prefix('error_')).join(y).to_csv(out/'errors.csv')
    betas.to_csv(out/'dollar_betas.csv')
    betas.groupby(betas.index.year).median().to_csv(out/'dollar_beta_medians.csv',index_label='year')
    result=central_test(z.OLS.to_numpy())
    print(result)
    (out/'normality.json').write_text(json.dumps(result,indent=2))
    core=abs(z.OLS)<3
    stats=[]
    for m in err:
        for name,mask in [('all',y.notna()),('core',core),('tail',~core),
                          *[(str(i),y.index.year==i) for i in range(2021,2026)]]:
            a=err.OLS[mask].to_numpy()
            b=err[m][mask].to_numpy()
            row=dict(model=m,sample=name,**score(y[mask].to_numpy(),b))
            if name=='all':
                row['lo'],row['hi']=paired_interval(a,b)
            stats.append(row)
    stats=pd.DataFrame(stats)
    stats.to_csv(out/'metrics.csv',index=False)
    print(stats.query('sample=="all"').round(4).to_string(index=False))
    split=[]
    for m in err:
        for label,sub in [('2021-23',err.loc[:'2023']),('2024-25',err.loc['2024':])]:
            split.append(dict(model=m,sample=label,**score(y.loc[sub.index].to_numpy(),sub[m].to_numpy())))
    pd.DataFrame(split).to_csv(out/'subperiods.csv',index=False)
    trades=[]
    hedge=[]
    for m in ['OLS','T5','T10','K0.001','K0.0001','TrimOLS']:
        for clock in ['next','weekly']:
            for lo,hi in [(1,3),(1,np.inf),(1.5,3),(2,3),(3,np.inf)]:
                t=simulate(z[m],spot,clock,low=lo,high=hi)
                if t.empty:continue
                v=t.net.to_numpy()
                a,b=mean_interval(v)
                curve=np.r_[0,v.cumsum()]
                row=dict(model=m,timing=clock,low=lo,high=hi,n=len(t),gross=t.gross.mean(),
                         net=v.mean(),lo=a,hi=b,total=v.sum(),win=(v>0).mean(),worst=v.min(),
                         drawdown=min(curve-np.maximum.accumulate(curve)))
                trades.append(row)
                if lo==1 and hi==3:
                    t['exit_ols_z']=z.OLS.reindex(t.exit).to_numpy()
                    t.to_csv(out/f'{m}_{clock}.csv')
                    if m=='OLS':
                        for L in [25,50,75,100]:
                            # Perfectly matched terminal payoff, hypothetical. No option quotes.
                            after=t.gross.clip(lower=-L)-2
                            for part,seq in [('all',after),('2021-23',after.loc[:'2023']),('2024-25',after.loc['2024':])]:
                                prem=5.
                                nv=seq.to_numpy()-prem
                                x1,x2=mean_interval(nv)
                                hedge.append(dict(timing=clock,part=part,n=len(seq),floor_bp=-L,
                                    max_premium_to_break_even=seq.mean(),assumed_premium=prem,
                                    net=nv.mean(),lo=x1,hi=x2,net_worst=nv.min(),
                                    pnl_after_extra_capped_loss=nv.sum()-(L+2+prem)))
    pd.DataFrame(hedge).to_csv(out/'protection.csv',index=False)
    trades=pd.DataFrame(trades)
    trades.to_csv(out/'strategies.csv',index=False)
    print(trades.query('low==1 and high==3').round(3).to_string(index=False))


if __name__=='__main__':
    main()
