"""Offline, hand-checkable unit checks for historical FX research."""
import numpy as np
import pandas as pd
import pytest

from factor_pipeline.krw import estimate, inputs, paired_interval, study, clock_study


def fixture(n=430):
    rng=np.random.default_rng(1234)
    d=pd.bdate_range("2020-08-03",periods=n)
    c="EUR GBP CAD CHF CNY TWD SGD JPY risk us_rate chips market sox_spread sp500 rate_gap flow"
    x=pd.DataFrame(rng.normal(size=(n,len(c.split()))),index=d,columns=c.split())
    x["prior"]=1300.
    x["KRW"]=3 + 2*x.EUR + x.CNY + rng.normal(size=n)
    x["spot"]=x.prior*(1+x.KRW/10000)
    x["crsp_asof"]=x.index.shift(-1)
    return x


def test_same_day_krw_never_enters_fit():
    x=fixture()
    a=estimate(inputs(x),["dollar","asia"])
    x.loc[x.index[-1],"KRW"]+=100
    x.loc[x.index[-1],"spot"]+=13
    b=estimate(inputs(x),["dollar","asia"])
    pd.testing.assert_frame_equal(a.iloc[:-1],b.iloc[:-1])
    assert a.fit_bp.iloc[-1]==b.fit_bp.iloc[-1]
    assert b.residual_won.iloc[-1]-a.residual_won.iloc[-1]==pytest.approx(13)
    assert (a.train_end<a.index).all()


def test_numerical_equivalence_and_units():
    x=inputs(fixture())
    f=["dollar","asia","chips","flow"]
    x.flow*=1e11
    a=estimate(x,f)
    for t in (126,200,len(x)-1):
        z=x[f].iloc[t-126:t].copy()
        z.flow/=1e11
        coeff=np.linalg.lstsq(np.column_stack([np.ones(126),z]),
                             x.KRW.iloc[t-126:t],rcond=None)[0]
        expected=np.r_[1,x[f].iloc[t].to_numpy()/[1,1,1,1e11]] @ coeff
        assert a.fit_bp.loc[x.index[t]]==pytest.approx(expected)
    np.testing.assert_allclose(a.pnl_krw_mn_10m_usd,10*(a.fit_won+a.residual_won))
    assert a.z.iloc[:60].isna().all()
    assert a.z.iloc[60]==pytest.approx((a.error_bp.iloc[60]-a.error_bp.iloc[:60].mean())/
                                     a.error_bp.iloc[:60].std())


def test_different_source_coverage():
    x=fixture()
    x.loc[x.index[::4],"flow"]=np.nan
    runs,stats,skipped=study(x,bootstrap=False)
    assert not skipped
    assert len(runs["six"])<len(runs["two"])
    sub=estimate(inputs(x.dropna(subset=["flow"])),["dollar","asia"])
    ref=sub.loc[runs["six"].index]
    row=stats[(stats.model=="six")&(stats.period=="all")].iloc[0]
    assert row.matched_two_bp==pytest.approx(np.sqrt((ref.error_bp**2).mean()))
    without=study(x.drop(columns=["flow","rate_gap"]),bootstrap=False)[0]
    assert "six" not in without and "plus_gap" not in without


def test_reject_same_session_and_nonidentifiable_regression():
    x=fixture()
    x.loc[x.index[-1],"crsp_asof"]=x.index[-1]
    with pytest.raises(ValueError):
        inputs(x)
    x["other"]=x["CNY"]
    with pytest.raises(ValueError):
        estimate(x,["CNY","other"])
    with pytest.raises(ValueError):
        estimate(x,["KRW"])


def test_paired_interval_degenerate_case():
    a=np.array([1.,-1.]*50)
    assert tuple(paired_interval(a,2*a,reps=100))==(1.,1.)


def test_align_clocks_before_fitting():
    x=fixture()
    x['seoul_flow']=x.flow.shift(-1)
    x['seoul_print_date']=x.index
    x.loc[x.index[::15],'flow']=np.nan
    x.loc[x.index[::11],'seoul_flow']=np.nan
    r,s=clock_study(x,bootstrap=False)
    assert set(r)=={'two','five','six','six_seoul'}
    assert s.loc[s.period=='all','n'].nunique()==1
    for t in r.values():
        assert t.index.equals(r['two'].index)
        assert t.train_end.equals(r['two'].train_end)
    x.loc[x.index[-2],'seoul_print_date']=x.index[-1]
    with pytest.raises(ValueError):
        clock_study(x)
