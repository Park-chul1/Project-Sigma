"""Build the offline recap from three matched, locally computed report folders."""
from pathlib import Path
import json
import argparse
import pandas as pd
import numpy as np


def build(root,panel,out):
    runs={w:root/('main-release' if w==126 else f'w{w}-release') for w in (63,126,252)}
    meta=json.loads((panel/'manifest.json').read_text())
    import hashlib
    if hashlib.sha256((panel/'aligned.csv').read_bytes()).hexdigest()!=meta['panel_sha256']:
        raise ValueError('Bad panel digest')
    px=pd.read_csv(panel/'normalized_fx.csv',index_col='date').dropna()
    prior_day=px.index.to_series().shift()
    fits={}
    for w,folder in runs.items():
        info=json.loads((folder/'run.json').read_text())
        if w!=info['window'] or info['source']['panel_sha256']!=meta['panel_sha256']:
            raise ValueError('All files must use the same verified panel')
        fits[w]=pd.read_csv(folder/'matched_six_seoul.csv',index_col='date')
    x=fits[126]
    table=x[['prior','spot','z','flag']].copy()
    table['prior_date']=prior_day.reindex(x.index)
    table['actual_bp']=x.KRW
    table['fitted_bp']=x.fit_bp
    table['residual_bp']=x.error_bp
    keys=['dollar','asia','risk','rate_gap','chips','seoul_flow','intercept']
    for a in keys:
        table[a+'_bp']=x[a+'_won']*10000/x.prior
    for w,f in fits.items():
        table[f'fitted_{w}_bp']=f.fit_bp
        table[f'z_{w}']=f.z
    if table.isna().any().any():
        raise ValueError('Inconsistent history')
    np.testing.assert_allclose(table[[a+'_bp' for a in keys]].sum(axis=1),x.fit_bp,atol=1e-8)
    stats=pd.read_csv(runs[126]/'matched.csv')
    perf=stats.pivot(index='period',columns='model',values='rmse_bp')
    years=[[k if k!='all' else 'All',*row] for k,row in perf[['two','five','six','six_seoul']].iterrows()]
    delta=perf.six_seoul-perf.five
    last=perf.index[-2]
    caption=(f"Same-date flow changed RMSE by {delta['all']:+.2f} bp overall and {delta[last]:+.2f} bp in {last}. "
             f"The model flagged {int(x.flag.sum())} dates for review. These are contemporaneous comparisons.")
    payload=[['date',*table.columns],list(table.itertuples(name=None)),
             dict(example=dict(usd_receipt=10000000,short_usd=8000000,strike=1410),
                  example_date='2024-12-03' if '2024-12-03' in table.index else table.index[-1],
                  last_input=table.index[-1],years=years,caption=caption)]
    template=Path(__file__).with_name('krw_desk.html').read_text(encoding='utf-8')
    safe=json.dumps(payload,allow_nan=False,separators=(',',':')).replace('<', r'\u003c')
    with out.open('x',encoding='utf-8') as f:
        f.write(template.replace('__DATA__',safe))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ['root','panel','out']:
        parser.add_argument('--'+key,type=Path,required=True)
    build(**vars(parser.parse_args()))
