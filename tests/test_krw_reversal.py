import numpy as np
import pandas as pd

from scripts.krw_reversal import hac, placebo, signed_move


def test_boundaries_and_no_future_filter():
    z=pd.Series([1.99,2.,-2.9,3.,np.nan])
    v=signed_move(z,pd.Series([0,1,-500,1,1]),2.,3.)
    assert v.dropna().to_list()==[-1,-500]


def test_hac_preserves_missing_dates():
    x=np.arange(100,dtype=float)
    y=-.4*x+np.sin(x)
    x[20:25]=np.nan
    y[3]=np.nan
    s=hac(y,x)
    assert s['n']==94 and s['low']<-.4<s['high']


def test_permutation_keeps_weekdays_and_years():
    t=pd.DataFrame(dict(entry=pd.to_datetime(['2023-01-03','2024-01-02','2024-01-03']),
                        position=[1,-1,1],gross=[3.,2.,1.],net=[1.,0.,-1.]))
    assert placebo(t,reps=30)['conditional_null_mean']==0
