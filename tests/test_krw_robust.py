import numpy as np
import pandas as pd

from scripts.krw_robust import kalman_batch, student, simulate, fits, central_test


def test_convergence_and_outlier():
    x=np.column_stack([np.ones(60),np.linspace(-1,1,60)])
    y=x@np.array([1.,2.])+np.sin(np.arange(60))*.1
    y[-1]+=40
    ols=np.linalg.lstsq(x,y,rcond=None)[0]
    np.testing.assert_allclose(kalman_batch(x,y,[0])[0],ols,atol=1e-5)
    assert abs(student(x,y,5)[1]-2)<.05


def test_prior_only_and_shock_in_pnl():
    dates=pd.bdate_range("2024-01-01",periods=14)
    spot=pd.Series(100.,index=dates)
    spot.loc['2024-01-10']=110
    z=pd.Series([1.2,3.4],index=dates[[4,9]])
    t=simulate(z,spot,'weekly')
    assert len(t)==1 and t.entry.iloc[0]==pd.Timestamp("2024-01-09")
    assert np.isclose(t.net.iloc[0],-1002)


def test_current_target_excluded():
    rng=np.random.default_rng(19)
    keys='EUR GBP CAD CHF CNY TWD SGD risk rate_gap chips flow seoul_flow KRW'.split()
    data=pd.DataFrame(rng.normal(size=(203,len(keys))),columns=keys,index=pd.bdate_range('2022-01-03',periods=203))
    data['prior']=1300.
    data['spot']=data.prior*(1+data.KRW/1e4)
    a, _, betas = fits(data, return_betas=True)
    assert betas.index.equals(a.index) and betas.columns.equals(a.columns)
    # Doubling the USD basket should halve all raw slopes, with no change in fitted moves.
    scaled=data.copy()
    scaled[['EUR','GBP','CAD','CHF']] *= 2
    fitted, _, scaled_betas = fits(scaled, return_betas=True)
    pd.testing.assert_frame_equal(fitted,a)
    pd.testing.assert_frame_equal(scaled_betas * 2,betas)
    data.loc[data.index[-1],'KRW']+=50
    data.loc[data.index[-1],'spot']+=6.5
    b, _, after = fits(data, return_betas=True)
    pd.testing.assert_frame_equal(betas,after)
    pd.testing.assert_frame_equal(a,b)
    assert central_test(np.array([-3.,0.,3.]),reps=10)['tails']==2
