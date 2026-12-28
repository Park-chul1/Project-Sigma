"""Rebuild terminal targets and coefficient fits from immutable saved CRSP inputs.

The default/primary fit withholds terminal labels with unverified availability.
A separate hindsight fit is an explanatory sensitivity, never a PIT claim.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from factor_pipeline.panel import compute_forward_returns, corporate_action_values, delisting_dates, TERMINAL_VALUE_POLICY
from factor_pipeline.estimation import estimate_factor_returns
from factor_pipeline.diagnostics import array_summary
from scripts.run_idealized_backtest import run, performance


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def rebuild(source: Path, output: Path, baseline: Path, config_path: Path):
    source, output, baseline = source.resolve(), output.resolve(), baseline.resolve()
    if output.exists():
        raise ValueError('Use a new output directory; never replace a prior experiment')
    output.mkdir(parents=True)
    meta = pd.read_csv(source / 'tickers.csv', dtype={'ticker': str})
    tickers = meta.ticker.tolist()
    dates = pd.DatetimeIndex(pd.to_datetime(pd.read_csv(source/'dates.csv').date))
    bars = pd.read_parquet(source/'daily_bars.parquet', columns=['date','ticker','close'])
    bars.ticker = bars.ticker.astype(str)
    bars.date = pd.to_datetime(bars.date)
    close = bars.pivot(index='date', columns='ticker', values='close').reindex(index=dates, columns=tickers)
    del bars
    old_summary = json.loads((source/'pipeline_summary.json').read_text())
    params = old_summary['params']
    horizon = params['horizon']
    tradable = np.load(source/'tradable_mask.npy')
    old_r = np.load(source/'r.npy')
    r = compute_forward_returns(close, horizon, old_summary['max_abs_forward_return'], meta).to_numpy()
    r = np.where(tradable, r, np.nan)
    terminal = np.zeros_like(tradable)
    for i, event in enumerate(delisting_dates(meta, tickers)):
        if pd.notna(event):
            terminal[:-horizon, i] = (dates[:-horizon] < event) & (dates[horizon:] >= event)
    crossing_events = terminal.copy()
    terminal &= np.isfinite(r)
    training = tradable & ~terminal
    audit = corporate_action_values(close, meta)
    audit['label_used_in_primary_fit'] = False
    audit['in_price_window'] = audit.basis_date.between(dates[0], dates[-1])
    audit.to_csv(output/'corporate_action_audit.csv',index=False)
    changed = ~(np.isclose(old_r, r, atol=1e-14, rtol=0, equal_nan=True))
    assert not (changed & ~crossing_events).any(), "Ordinary target returns changed unexpectedly"
    change_rows, change_columns = np.where(changed)
    pd.DataFrame({'date':dates[change_rows], 'ticker':np.array(tickers)[change_columns],
                  'old_target':old_r[changed], 'new_target':r[changed]}).to_csv(output/'changed_targets.csv',index=False)
    np.save(output/'r.npy',r)
    np.save(output/'terminal_return_mask.npy',terminal)
    np.save(output/'training_mask.npy',training)
    X = np.load(source/'X.npy',mmap_mode='r')
    source_hashes = {name:digest(source/name) for name in ['X.npy','r.npy','factor_returns.npy','tradable_mask.npy','tickers.csv','daily_bars.parquet','factor_names.csv','pipeline_summary.json']}
    baseline_manifest = {name:digest(baseline/name) for name in ['daily_returns.csv','position_outcomes.csv','summary.json']}
    report = {'source':str(source),'source_sha256':source_hashes, 'baseline':str(baseline),
        'baseline_sha256':baseline_manifest, 'terminal_value_policy':TERMINAL_VALUE_POLICY,
        'changed_targets':int(changed.sum()),'changed_target_dates':int(changed.any(axis=1).sum()),
        'finite_terminal_labels_withheld':int(terminal.sum()),
        'unresolved_events_within_price_window':int(((audit.status!='priced') & audit.in_price_window).sum()),
        'X_rebuilt':False,'X_dependency_audit':'Price/volume and fundamental factors, normalization and screening depend on bars, fundamentals and tradability, not forward r or terminal return metadata. X/factor_names/filters retained byte-for-byte.',
        'limits':['No known event payment or CRSP information-availability date.', 'Terminal marks recognize retrospective economic value at the event boundary, not cash availability or successor share delivery.', 'Ordinary missing-exit zero placeholders, zero costs, dividend omission and full-panel factor screening retained.'],
        'scenarios':{}}
    (output/'source_manifest.json').write_text(json.dumps(report,indent=2)+'\n')
    config = json.loads(config_path.read_text())
    for mode in ['fixed_orders', 'conservative_refit', 'retrospective_refit']:
        print(f'Preparing {mode}',flush=True)
        if mode=='fixed_orders':
            model_source=source
            availability='Original coefficients and planned orders held fixed; historical assumed 50% terminal labels remain. Only terminal P&L changes.'
        else:
            model_source=output/mode/'model'
            model_source.mkdir(parents=True)
            # Link immutable input products, never write through their links.
            replaced={'r.npy','factor_returns.npy','terminal_return_mask.npy','training_mask.npy','pipeline_summary.json','ridge_diagnostics.csv','corporate_action_audit.csv','weights.npy','positions.npy','scores.npy','f_pred.npy'}
            for file in source.iterdir():
                if file.name not in replaced:
                    (model_source/file.name).symlink_to(file.resolve(),target_is_directory=file.is_dir())
            for name in ['r.npy','terminal_return_mask.npy']:
                (model_source/name).symlink_to(output/name)
            fitting_mask=training if mode=='conservative_refit' else tradable
            np.save(model_source/'training_mask.npy',fitting_mask)
            f, diagnostics=estimate_factor_returns(X,r,min_names=params['min_names'],ridge=float(params['ridge']),universe_mask=fitting_mask,solver=params['ridge_solver'],n_jobs=params['estimation_workers'],return_diagnostics=True)
            np.save(model_source/'factor_returns.npy',f)
            diagnostics.insert(0,'date',dates)
            diagnostics.to_csv(model_source/'ridge_diagnostics.csv',index=False)
            availability=('All terminal labels withheld from rolling factor fitting because verified available-at timestamps are absent; retained in r and execution P&L.' if mode=='conservative_refit' else 'HINDSIGHT SENSITIVITY: realized terminal values used in next-day coefficient fits without proven available-at dates. This scenario is not point-in-time verified.')
            marker={'mode':mode,'terminal_label_availability':availability,'source':str(source),'changed_targets':int(changed.sum()),'fitting_terminal_labels':int((fitting_mask & terminal).sum()),'factor_returns_changed_dates':int((~np.isclose(f,np.load(source/'factor_returns.npy'),atol=1e-14,rtol=0,equal_nan=True)).any(axis=1).sum())}
            (model_source/'corporate_action_rebuild.json').write_text(json.dumps(marker,indent=2)+'\n')
            summary=dict(old_summary)
            summary['source_built_at_utc'] = old_summary.get('built_at_utc')
            summary['built_at_utc'] = datetime.now(timezone.utc).isoformat()
            summary['params'] = dict(params, out_dir=str(model_source), rebuild_from_saved_source=str(source))
            summary['data_policy']=dict(old_summary['data_policy'])
            summary['data_policy'].pop('delisting_recovery_fraction',None)
            summary['data_policy']['delisting']=TERMINAL_VALUE_POLICY
            summary['data_policy']['terminal_label_availability']=availability
            summary['corporate_action_rebuild']=marker
            summary['r'] = array_summary('r', r)
            summary['factor_returns'] = array_summary('factor_returns', f)
            selected = diagnostics['selected_ridge'].replace([np.inf, -np.inf], np.nan).dropna()
            summary['ridge'] = dict(old_summary['ridge'],
                finite_dates=int(np.isfinite(f).all(axis=1).sum()),
                selected_lambda_dates=int(selected.size),
                median_selected_lambda=float(selected.median()) if len(selected) else None,
                min_selected_lambda=float(selected.min()) if len(selected) else None,
                max_selected_lambda=float(selected.max()) if len(selected) else None)
            summary['training_mask'] = {'true_count':int(fitting_mask.sum()),
                'terminal_labels_withheld_without_verified_availability':int((terminal & ~fitting_mask).sum())}
            (model_source/'pipeline_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
            shutil.copyfile(output/'corporate_action_audit.csv',model_source/'corporate_action_audit.csv')
        run_config=dict(config)
        run_config.update(input_dir=str(model_source),out_dir=str(output/mode/'backtest'), reports_dir=str(output/mode/'report'),daily_bars_path=str(source/'daily_bars.parquet'),execution_bars_path=str(source/'daily_bars.parquet'))
        cfg_file=output/f'{mode}.json';cfg_file.write_text(json.dumps(run_config,indent=2)+'\n')
        run(cfg_file)
        result=json.loads((output/mode/'backtest/summary.json').read_text())
        report['scenarios'][mode]=result['metrics']|{'zero_assumption_count':result['zero_assumption_count'],'terminal_positions':result['confirmed_delisting_terminal_values'],'availability':availability}
        if mode=='fixed_orders':
            original=pd.read_csv(baseline/'position_outcomes.csv',dtype={'ticker':str})
            revised=pd.read_csv(output/mode/'backtest/position_outcomes.csv',dtype={'ticker':str})
            keys=['signal_date','ticker']
            cols=keys+['planned_weight','weight']
            pd.testing.assert_frame_equal(original[cols].reset_index(drop=True),revised[cols].reset_index(drop=True),check_exact=True)
            report['fixed_orders_exactly_reconciled']=True
            event=revised.loc[revised.delisting_settlement].merge(original[keys+['adjusted_exit_price','modeled_security_return','portfolio_return_contribution']],on=keys,suffixes=('','_old'))
            event=event.merge(meta[['ticker','symbol','delistingdt','delret','delactiontype','delstatustype','delreasontype']],on='ticker',how='left')
            event.to_csv(output/'fixed_order_event_reconciliation.csv',index=False)
        (output/'comparison.json').write_text(json.dumps(report,indent=2)+'\n')
    report['scenarios']['original_baseline']=json.loads((baseline/'summary.json').read_text())['metrics']
    for name,h in source_hashes.items():
        assert digest(source/name)==h, f'Immutable source changed: {name}'
    report['source_hashes_unchanged_after_run']=True
    (output/'comparison.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report['scenarios'],indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--out-dir',type=Path,required=True)
    p.add_argument('--baseline',type=Path,required=True)
    p.add_argument('--config',type=Path,default=ROOT/'configs/idealized_crsp_ewma20.json')
    a=p.parse_args();rebuild(a.source,a.out_dir,a.baseline,a.config)
