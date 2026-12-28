"""Rebuild frozen Xv2 definitions from saved source data into a NEW directory.

No WRDS refresh, original-array overwrite, parameter search or significance-based
selection. Terminal outcomes remain in P&L and are withheld from online fitting.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import gc
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from factor_pipeline.panel import bars_long_to_panel, compute_forward_returns, corporate_action_values, delisting_dates
from factor_pipeline.fundamental_factors import build_ttm_financials, fundamentals_to_daily, build_fundamental_factors, build_multiclass_issuer_mask
from factor_pipeline.price_volume_factors import build_price_volume_factors
from factor_pipeline.preprocess import preprocess_factor
from factor_pipeline.estimation import estimate_factor_returns
from factor_pipeline.diagnostics import array_summary
from scripts.run_idealized_backtest import run


def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()


def save(path, value):
    Path(path).write_text(json.dumps(value,indent=2,default=str)+'\n')


def rebuild(source: Path, out: Path, config_path: Path):
    source,out=source.resolve(),out.resolve()
    if out.exists():raise ValueError('Xv2 requires a NEW output directory')
    model=out/'model';model.mkdir(parents=True)
    summary=json.loads((source/'pipeline_summary.json').read_text());params=summary['params']
    source_names=['X.npy','r.npy','factor_returns.npy','dates.csv','tickers.csv','factor_names.csv','tradable_mask.npy','daily_bars.parquet','financials_flat.parquet','financials_ttm.parquet','nasdaq_membership.parquet','pipeline_summary.json']
    manifest={'source':str(source),'created_at_utc':datetime.now(timezone.utc).isoformat(),
        'inputs':{name:sha256(source/name) for name in source_names},
        'code':{str(p.relative_to(ROOT)):sha256(p) for d in ['factor_pipeline','backtests','scripts'] for p in (ROOT/d).glob('*.py')}}
    save(out/'source_manifest.json',manifest)
    meta=pd.read_csv(source/'tickers.csv',dtype={'ticker':str});tickers=meta.ticker.tolist()
    dates=pd.DatetimeIndex(pd.to_datetime(pd.read_csv(source/'dates.csv').date))
    mask=np.load(source/'tradable_mask.npy');mask_frame=pd.DataFrame(mask,index=dates,columns=tickers)
    bars=pd.read_parquet(source/'daily_bars.parquet');bars.ticker=bars.ticker.astype(str)
    panels=bars_long_to_panel(bars,tickers);del bars;gc.collect()
    horizon=params['horizon']
    returns=compute_forward_returns(panels['adj_close'],horizon,summary['max_abs_forward_return'],meta).where(mask_frame).to_numpy(float)
    terminal=np.zeros_like(mask)
    for i,event in enumerate(delisting_dates(meta,tickers)):
        if pd.notna(event):terminal[:-horizon,i]=(dates[:-horizon]<event)&(dates[horizon:]>=event)
    terminal &= np.isfinite(returns)
    training=mask&~terminal
    for name,a in [('r.npy',returns),('terminal_return_mask.npy',terminal),('training_mask.npy',training)]:np.save(model/name,a)
    corporate_action_values(panels['adj_close'],meta).to_csv(model/'corporate_action_audit.csv',index=False)
    replaced={'X.npy','r.npy','factor_returns.npy','factor_names.csv','pipeline_summary.json','financials_ttm.parquet','factor_diagnostics_raw.csv','factor_diagnostics_preprocessed.csv','fundamental_factor_coverage.csv','ridge_diagnostics.csv','terminal_return_mask.npy','training_mask.npy','weights.npy','scores.npy','positions.npy','f_pred.npy'}
    for file in source.iterdir():
        if file.name not in replaced:(model/file.name).symlink_to(file.resolve(),target_is_directory=file.is_dir())
    oldX=np.load(source/'X.npy',mmap_mode='r')
    X=np.lib.format.open_memmap(model/'X.npy',mode='w+',dtype='float64',shape=oldX.shape)
    names=[];diagnostics=[];changes=[]
    def consume(factors):
        for name in list(factors):
            raw=factors.pop(name).where(mask_frame)
            arr=raw.to_numpy(float)
            z=preprocess_factor(raw,min_names=params['min_names']).to_numpy(float)
            k=len(names);names.append(name)
            finite=np.isfinite(z);expected=np.where(finite,z,0.)
            X[:,:,k]=expected
            delta=expected-oldX[:,:,k]
            diagnostics.append({'factor':name,'kept':True,'raw_finite_ratio':float(np.isfinite(arr).mean()),'processed_finite_ratio':float(finite.mean()),'finite_dates':int(finite.any(axis=1).sum()),'min_factor_coverage':params['min_factor_coverage'],'drop_reason':'','corr_with':'','corr_value':np.nan,'corr_overlap':0,'fixed_predeclared_schema':True,'raw_nonfinite_not_nan':int(np.isinf(arr).sum())})
            changes.append({'factor':name,'column':k,'changed_cells_1e12':int((np.abs(delta)>1e-12).sum()),'max_abs_change':float(np.max(np.abs(delta))),'rms_change':float(np.sqrt(np.mean(delta*delta))),'neutral_zero_fraction':float((expected==0).mean())})
            print(f'Xv2 {len(names)}/45 {name}: changed {changes[-1]["changed_cells_1e12"]:,}',flush=True)
            pd.DataFrame(changes).to_csv(out/'exposure_changes.csv',index=False)
            del raw,arr,z,finite,expected,delta;gc.collect()
        X.flush()
    consume(build_price_volume_factors(panels))
    flat=pd.read_parquet(source/'financials_flat.parquet')
    ttm=build_ttm_financials(flat,min_quarters=params['ttm_min_quarters']);del flat;gc.collect()
    ttm.to_parquet(model/'financials_ttm.parquet',index=False)
    multiclass=build_multiclass_issuer_mask(ttm,dates,tickers,panels['market_cap'])
    np.save(model/'multiclass_issuer_mask.npy',multiclass.to_numpy(bool))
    ti,ni=np.where(multiclass.to_numpy())
    pd.DataFrame({'date':dates[ti],'ticker':np.asarray(tickers)[ni]}).to_csv(out/'quarantined_multiclass_security_days.csv',index=False)
    incomplete=int(ttm.ttm_incomplete.sum())
    old_ttm=pd.read_parquet(source/'financials_ttm.parquet',columns=['revenues','net_income'])
    flow_invalidated={c:int((np.isfinite(old_ttm[c])&~np.isfinite(ttm[c])).sum()) for c in old_ttm}
    del old_ttm;gc.collect()
    fund=fundamentals_to_daily(ttm,dates,tickers);del ttm;gc.collect()
    factors=build_fundamental_factors(fund,panels['raw_close'],market_cap=panels['market_cap'],multiclass_mask=multiclass)
    del fund,panels;gc.collect()
    consume(factors)
    assert len(names)==45
    pd.DataFrame({'factor':names}).to_csv(model/'factor_names.csv',index=False)
    diagnostics=pd.DataFrame(diagnostics)
    diagnostics.to_csv(model/'factor_diagnostics_preprocessed.csv',index=False)
    diagnostics[['factor','raw_finite_ratio','raw_nonfinite_not_nan']].to_csv(model/'factor_diagnostics_raw.csv',index=False)
    diagnostics.iloc[27:].to_csv(model/'fundamental_factor_coverage.csv',index=False)
    print('Estimating conservative factor coefficients from corrected X',flush=True)
    f,ridge=estimate_factor_returns(X,returns,min_names=params['min_names'],ridge=float(params['ridge']),universe_mask=training,solver=params['ridge_solver'],n_jobs=params['estimation_workers'],return_diagnostics=True)
    np.save(model/'factor_returns.npy',f);ridge.insert(0,'date',dates);ridge.to_csv(model/'ridge_diagnostics.csv',index=False)
    availability='All finite terminal labels withheld from rolling fitting because verified information-availability timestamps are absent; terminal outcomes retained in r and held-position P&L.'
    exposure={'version':'Xv2_final','schema':'45 predeclared factors in source order; no future coverage/correlation selection','definitions':['Finite-only normalization before winsorization','Contiguous fiscal-quarter TTM; incomplete and field-missing TTM flows stop forward fill','Delayed older-quarter events recompute latest-known TTM without rolling back latest balances; event availability and anchor provenance retained','Raw price times raw volume for economic dollar liquidity and $1m gate','Parkinson volatility uses square root','Amihud is mean daily abs simple return per raw dollar','252-session snapshot growth renamed; calculation unchanged','Known concurrent GVKEY-linked class market ratios quarantined; observed classes not silently summed'],
        'incomplete_ttm_rows':incomplete,'previous_finite_ttm_flows_invalidated':flow_invalidated,
        'quarantined_multiclass_security_days':int(multiclass.to_numpy().sum()),'quarantined_multiclass_securities':int(multiclass.any().sum()),
        'terminal_labels_withheld':int(terminal.sum()),'original_X_sha256':manifest['inputs']['X.npy'],'new_X_sha256':sha256(model/'X.npy'),
        'limits':['Unknown/unlisted share classes and ADR conversion denominators remain unresolved beyond detected multiclass cases.','Standard Compustat history is not vintage filings; release date does not verify availability of every field.','Zero execution costs, ordinary missing-exit placeholders and retrospective terminal valuation remain.','All periods have been researched; no untouched live or prospective holdout is claimed.']}
    save(model/'exposure_rebuild.json',exposure)
    save(model/'corporate_action_rebuild.json',{'mode':'Xv2_conservative_refit','terminal_label_availability':availability,'fitting_terminal_labels':0})
    summary['source_built_at_utc']=summary.get('built_at_utc');summary['built_at_utc']=datetime.now(timezone.utc).isoformat()
    summary['params']=dict(params,out_dir=str(model),rebuild_from_saved_source=str(source))
    summary['data_policy'].pop('delisting_recovery_fraction',None)
    summary['data_policy'].update(delisting='Exact final ordinary exchange close times (1+DelRet); unpriced events unresolved.',terminal_label_availability=availability)
    summary['X']={'name':'X','shape':list(X.shape),'finite_ratio':1.0,'nan_count':0,'posinf_count':0,'neginf_count':0,'mean':float(np.mean(X)),'std':float(np.std(X))}
    summary['r']=array_summary('r',returns);summary['factor_returns']=array_summary('factor_returns',f)
    selected=ridge.selected_ridge.dropna()
    summary['ridge'].update(finite_dates=int(np.isfinite(f).all(axis=1).sum()),selected_lambda_dates=len(selected),median_selected_lambda=float(selected.median()),min_selected_lambda=float(selected.min()),max_selected_lambda=float(selected.max()))
    summary['factor_filtering'].update(fixed_predeclared_schema=True,selection='No full-window coverage or correlation selection',kept_factors=names,dropped_factors=[],high_corr_dropped_factors=[])
    summary['price_volume_factors']=names[:27];summary['fundamental_factors']=names[27:];summary['kept_fundamental_factors']=names[27:]
    summary['exposure_rebuild']=exposure;summary['training_mask']={'true_count':int(training.sum()),'terminal_labels_withheld_without_verified_availability':int(terminal.sum())}
    save(model/'pipeline_summary.json',summary)
    save(out/'MODEL_READY.json',{'model_path':str(model),'X_sha256':exposure['new_X_sha256'],'factor_returns_sha256':sha256(model/'factor_returns.npy')})
    print('MODEL_READY '+str(model),flush=True)
    cfg=json.loads(config_path.read_text());cfg.update(input_dir=str(model),out_dir=str(out/'backtest'),reports_dir=str(out/'report'),daily_bars_path=str(source/'daily_bars.parquet'),execution_bars_path=str(source/'daily_bars.parquet'))
    save(out/'config.json',cfg)
    del X,oldX,returns,training,multiclass;gc.collect()
    run(out/'config.json')
    manifest['all_source_hashes_unchanged']=all(sha256(source/n)==h for n,h in manifest['inputs'].items())
    manifest['outputs']={name:sha256(model/name) for name in ['X.npy','r.npy','factor_returns.npy','training_mask.npy','factor_names.csv','financials_ttm.parquet','pipeline_summary.json']}
    save(out/'source_manifest.json',manifest)
    assert manifest['all_source_hashes_unchanged']
    print('Xv2 complete; original inputs unchanged',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True);p.add_argument('--out-dir',type=Path,required=True)
    p.add_argument('--config',type=Path,default=ROOT/'configs/idealized_crsp_ewma20.json')
    a=p.parse_args();rebuild(a.source,a.out_dir,a.config)
