"""Economic invariants for Xv2, fixed before performance evaluation."""
import numpy as np
import pandas as pd
import pytest
from factor_pipeline.preprocess import preprocess_factor, build_exposure_tensor
from factor_pipeline.price_volume_factors import build_price_volume_factors
from factor_pipeline.fundamental_factors import (
    build_ttm_financials, fundamentals_to_daily, build_multiclass_issuer_mask,
    build_fundamental_factors,
)


def test_nonfinite_ratios_are_missing_before_winsorization_and_neutral_after_imputation():
    raw = pd.DataFrame([[1., 2., 3., np.inf, -np.inf, np.nan]])
    z = preprocess_factor(raw, min_names=3)
    assert z.iloc[0, 3:].isna().all()
    assert z.iloc[0, :3].mean() == pytest.approx(0)
    assert z.iloc[0, :3].std(ddof=0) == pytest.approx(1)
    x, names, _ = build_exposure_tensor({'ratio': raw}, min_names=3, fixed_schema=True)
    np.testing.assert_array_equal(x[0, 3:, 0], [0., 0., 0.])


def test_fixed_feature_schema_is_independent_of_future_coverage_and_duplicates():
    dates = pd.date_range('2024-01-01', periods=3)
    factors = {'first': pd.DataFrame([[1., 2., 3.]] * 3, index=dates),
               'duplicate': pd.DataFrame([[1., 2., 3.]] * 3, index=dates),
               'late': pd.DataFrame([[np.nan] * 3, [np.nan] * 3, [1., 2., 3.]], index=dates)}
    full, names, _ = build_exposure_tensor(factors, min_names=3, fixed_schema=True)
    prefix, prefix_names, _ = build_exposure_tensor({n:f.iloc[:2] for n,f in factors.items()}, min_names=3, fixed_schema=True)
    assert names == prefix_names == ['first', 'duplicate', 'late']
    np.testing.assert_array_equal(prefix, full[:2])


def test_parkinson_volatility_and_amihud_use_defined_daily_units():
    dates = pd.bdate_range('2024-01-01', periods=12)
    prices = 100 * 1.1 ** np.arange(12)
    raw_vol = np.where(np.arange(12) % 2, 10., 100.)
    close = pd.DataFrame({'A': prices}, index=dates)
    raw_close = close * 2.
    raw_volume = pd.DataFrame({'A': raw_vol}, index=dates)
    panel = {'adj_close': close, 'close': close, 'high': close * np.e,
             'low': close, 'open': close, 'volume': raw_volume * 3.,
             'raw_close': raw_close, 'raw_volume': raw_volume}
    factors = build_price_volume_factors(panel)
    # log(high/low)=1 for every day: sigma=sqrt(1/(4log2)).
    assert factors['parkinson_vol_20'].iloc[-1, 0] == pytest.approx(np.sqrt(1 / (4 * np.log(2))))
    # Eleven daily returns of 10%, each divided by THAT day's raw dollars.
    expected = np.mean(.1 / (2 * prices[1:] * raw_vol[1:]))
    assert factors['amihud_20'].iloc[-1, 0] == pytest.approx(expected)
    assert factors['log_dollar_vol_20'].iloc[-1, 0] == pytest.approx(np.log(np.mean(2 * prices * raw_vol)))
    assert np.isnan(factors['amihud_20'].iloc[9, 0])  # Only nine return/dollar pairs.


def test_missing_fiscal_quarter_breaks_ttm_and_stale_flow_fill_but_not_balances():
    ends = pd.to_datetime(['2022-03-31','2022-06-30','2022-09-30','2022-12-31','2023-06-30','2023-09-30','2023-12-31','2024-03-31'])
    flat = pd.DataFrame({'ticker':'A', 'end_date':ends,
        'available_date':ends + pd.Timedelta(days=35), 'revenues':np.arange(1.,9.),
        'net_income':np.arange(1.,9.),'assets':np.arange(101.,109.),
        'fiscal_year':[2022]*4+[2023]*3+[2024],
        'fiscal_period':['Q1','Q2','Q3','Q4','Q2','Q3','Q4','Q1']})
    ttm=build_ttm_financials(flat)
    assert ttm.loc[3,'revenues']==10
    assert ttm.loc[4:6,'ttm_incomplete'].all()
    assert ttm.loc[4:6,'revenues'].isna().all()
    assert ttm.loc[7,'revenues']==26
    dates=pd.date_range('2023-02-04','2024-05-10')
    daily=fundamentals_to_daily(ttm,dates,['A'])
    assert daily['revenues'].loc['2023-08-03','A']==10
    assert np.isnan(daily['revenues'].loc['2023-08-04','A'])
    assert daily['assets'].loc['2023-08-04','A']==105
    assert daily['revenues'].loc['2024-05-05','A']==26


def test_multiclass_company_numerator_does_not_use_single_class_capitalization():
    dates=pd.date_range('2024-01-01',periods=3)
    financials=pd.DataFrame({'ticker':['A','B','C'],'gvkey':['same','same','other'],
        'available_date':pd.to_datetime(['2023-01-01','2024-01-02','2023-01-01'])})
    caps=pd.DataFrame(100.,index=dates,columns=['A','B','C'])
    unsafe=build_multiclass_issuer_mask(financials,dates,list(caps.columns),caps)
    assert not unsafe.iloc[0].any()
    assert unsafe.loc[dates[1],['A','B']].all()
    assert not unsafe['C'].any()
    f=build_fundamental_factors({'net_income':caps/10,'assets':caps*2},caps,market_cap=caps,multiclass_mask=unsafe)
    assert f['earnings_yield'].loc[dates[0],'A']==.1
    assert np.isnan(f['earnings_yield'].loc[dates[1],'A'])
    assert f['earnings_yield'].loc[dates[1],'C']==.1
    assert f['roa'].loc[dates[1],'A']==.05
    assert 'revenue_growth_252d_snapshot' in f and 'revenue_growth_yoy' not in f


def test_delayed_old_quarter_updates_latest_ttm_at_release_without_balance_rollback():
    flat=pd.DataFrame({'ticker':'A','end_date':pd.to_datetime(['2022-06-30','2022-09-30','2023-03-31','2022-12-31']),
        'available_date':pd.to_datetime(['2022-08-01','2022-11-01','2023-05-01','2023-06-01']),
        'fiscal_year':[2022,2022,2023,2022],'fiscal_period':['Q2','Q3','Q1','Q4'],
        'revenues':[2.,3.,5.,4.],'net_income':[2.,3.,5.,4.],'assets':[200.,300.,500.,400.],
        'availability_source':['public']*4})
    ttm=build_ttm_financials(flat)
    latest=ttm.iloc[-1]
    assert latest['end_date']==pd.Timestamp('2023-03-31')
    assert latest['available_date']==pd.Timestamp('2023-06-01')
    assert latest['ttm_update_end_date']==pd.Timestamp('2022-12-31')
    assert latest['ttm_anchor_available_date']==pd.Timestamp('2023-05-01')
    assert latest['assets']==500 and latest['revenues']==14
    daily=fundamentals_to_daily(ttm,pd.date_range('2023-05-31','2023-06-02'),['A'])
    assert np.isnan(daily['revenues'].iloc[0,0])
    assert daily['revenues'].iloc[1,0]==14
    assert daily['assets'].eq(500).all().all()


def test_missing_current_ttm_field_is_a_barrier_and_next_valid_window_recovers():
    ends=pd.date_range('2022-03-31',periods=9,freq='QE-DEC')
    flat=pd.DataFrame({'ticker':'A','end_date':ends,'available_date':ends+pd.Timedelta(days=35),
        'revenues':1.,'net_income':[1.,1.,1.,1.,np.nan,2.,2.,2.,2.],'assets':100.})
    ttm=build_ttm_financials(flat)
    dates=pd.DatetimeIndex(ttm.available_date)
    daily=fundamentals_to_daily(ttm,dates,['A'])
    assert daily['net_income'].iloc[3,0]==4.
    assert daily['net_income'].iloc[4:8,0].isna().all()
    assert daily['revenues'].iloc[4:8,0].eq(4.).all()
    assert daily['net_income'].iloc[8,0]==8.
