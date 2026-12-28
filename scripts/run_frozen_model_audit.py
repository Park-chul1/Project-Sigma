"""Run the predeclared joint-refit diagnostics without modifying source arrays.

Feature lists and settings are frozen before results. These experiments are not
a strategy-selection procedure. The fixed nine use full-period hindsight.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backtests import close_to_next_open_daily as bt
from factor_pipeline.diagnostics import array_summary
from factor_pipeline.estimation import estimate_factor_returns
from factor_pipeline.panel import delisting_dates
from factor_pipeline.signals import predict_factor_returns
from factor_pipeline.universe import build_nasdaq_membership_mask, exclude_bottom_market_cap
from scripts.run_idealized_backtest import run as run_backtest


FIXED_NINE = ['parkinson_vol_20', 'hl_range_20', 'close_to_low_20',
    'dist_52w_high', 'amihud_20', 'price_kurt_63', 'ev_to_operating_income', 'roe', 'roa']


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def save(path: Path, data) -> None:
    path.write_text(json.dumps(data, indent=2, default=str) + '\n')


def ordinary_open_targets(opens: np.ndarray, dates: pd.DatetimeIndex,
                          metadata: pd.DataFrame, tickers: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Observed ordinary open-to-open returns, never terminal marks or zero gaps."""
    r = np.full(opens.shape, np.nan)
    entry, exit_price = opens[1:-1], opens[2:]
    valid = np.isfinite(entry) & np.isfinite(exit_price) & (entry > 0) & (exit_price > 0)
    r[:-2] = np.divide(exit_price, entry, out=np.full(entry.shape, np.nan), where=valid) - 1
    terminal = np.zeros(opens.shape, dtype=bool)
    for i, event in enumerate(delisting_dates(metadata, tickers)):
        if pd.notna(event):
            terminal[:-2, i] = (dates[:-2] < event) & (dates[2:] >= event)
            r[dates >= event, i] = np.nan
    r[terminal] = np.nan
    return r, terminal


def run(source: Path, out: Path, legacy_source: Path, config_path: Path,
        protocol_path: Path, selection_path: Path) -> None:
    source, out, legacy_source = source.resolve(), out.resolve(), legacy_source.resolve()
    if out.exists():
        raise ValueError('Model diagnostics require a NEW output directory')
    out.mkdir(parents=True)
    inputs = out / 'inputs'
    inputs.mkdir()
    names = pd.read_csv(source / 'factor_names.csv').factor.tolist()
    selection = json.loads(selection_path.read_text())
    chronological = selection['selected_factors']
    if any(name not in names for name in FIXED_NINE + chronological):
        raise ValueError('Frozen factor selection does not match source schema')
    dates = pd.DatetimeIndex(pd.to_datetime(pd.read_csv(source / 'dates.csv').date))
    meta = pd.read_csv(source / 'tickers.csv', dtype={'ticker': str})
    tickers = meta.ticker.tolist()
    cfg = json.loads(config_path.read_text())
    summary = json.loads((source / 'pipeline_summary.json').read_text())
    params = summary['params']
    if int(params['min_names']) != 30 or float(params['ridge']) != 1e-4:
        raise ValueError('Source fit settings differ from the frozen protocol')
    manifest = {'created_at_utc': datetime.now(timezone.utc).isoformat(), 'source': str(source),
        'protocol': {'path': str(protocol_path.resolve()), 'sha256': sha256(protocol_path)},
        'chronological_selection': {'path': str(selection_path.resolve()), 'sha256': sha256(selection_path)},
        'legacy_estimator': {'path': str(legacy_source), 'sha256': sha256(legacy_source)},
        'inputs': {p.name: sha256(p) for p in source.iterdir() if p.is_file()},
        'code': {str(p.relative_to(ROOT)): sha256(p) for folder in ['factor_pipeline', 'backtests', 'scripts'] for p in (ROOT / folder).glob('*.py')}}
    save(out / 'source_manifest.json', manifest)
    legacy_spec = importlib.util.spec_from_file_location('frozen_pre_centering_estimator', legacy_source)
    legacy = importlib.util.module_from_spec(legacy_spec)
    legacy_spec.loader.exec_module(legacy)
    panels = bt.load_daily_price_panels(source / 'daily_bars.parquet', dates, tickers)
    open_r, event_crossing = ordinary_open_targets(panels['open'].to_numpy(), dates, meta, tickers)
    tradable = np.load(source / 'tradable_mask.npy')
    membership = pd.read_parquet(source / 'nasdaq_membership.parquet')
    member = build_nasdaq_membership_mask(membership, dates, tickers)
    cap = exclude_bottom_market_cap(panels['market_cap'], member).to_numpy(bool)
    pit, _, _ = bt.build_point_in_time_universe_mask(meta, dates, tickers)
    raw_price = panels['raw_close'].to_numpy()
    dollar = raw_price * panels['raw_volume'].to_numpy()
    eligible = tradable & cap & pit & np.isfinite(raw_price) & (raw_price >= cfg['min_price']) & np.isfinite(dollar) & (dollar >= cfg['min_dollar_volume'])
    open_r[~tradable] = np.nan
    open_training = tradable & ~event_crossing
    np.save(inputs / 'open_targets.npy', open_r)
    np.save(inputs / 'open_terminal_crossing_mask.npy', event_crossing)
    np.save(inputs / 'open_training_mask.npy', open_training)
    np.save(inputs / 'eligible_training_mask.npy', open_training & eligible)
    np.save(inputs / 'signal_eligible_mask.npy', eligible)
    close_r = np.load(source / 'r.npy')
    pd.DataFrame({'date': dates, 'saved_tradable_names': tradable.sum(axis=1),
        'actual_signal_eligible_names': eligible.sum(axis=1),
        'close_finite_fitting_labels': (np.load(source / 'training_mask.npy') & np.isfinite(close_r)).sum(axis=1),
        'open_finite_fitting_labels': (open_training & np.isfinite(open_r)).sum(axis=1),
        'eligible_open_finite_fitting_labels': (open_training & eligible & np.isfinite(open_r)).sum(axis=1),
        'open_event_crossings_excluded': event_crossing.sum(axis=1)}).to_csv(inputs / 'target_and_universe_counts.csv', index=False)
    del panels, raw_price, dollar, member, membership, cap, pit, close_r, open_r, tradable, open_training, eligible, event_crossing
    gc.collect()

    # A single immutable sliced X per feature set is shared by its scenarios.
    source_X = np.load(source / 'X.npy', mmap_mode='r')
    subset_paths = {'all45': source / 'X.npy'}
    subsets = {'all45': names, 'nine': FIXED_NINE, 'chronological': chronological}
    for key in ['nine', 'chronological']:
        columns = [names.index(n) for n in subsets[key]]
        dest = inputs / f'{key}_X.npy'
        subset = np.lib.format.open_memmap(dest, mode='w+', dtype='float64', shape=(*source_X.shape[:2], len(columns)))
        for t in range(len(dates)):
            subset[t] = source_X[t][:, columns]
        subset.flush()
        del subset
        subset_paths[key] = dest
    del source_X
    scenarios = [
        ('baseline45_close_legacy', 'all45', 'close', 'baseline', False, '2024-01-01'),
        ('nine_close_legacy', 'nine', 'close', 'legacy', False, '2024-01-01'),
        ('all45_close_centered', 'all45', 'close', 'centered', False, '2024-01-01'),
        ('nine_close_centered', 'nine', 'close', 'centered', False, '2024-01-01'),
        ('all45_open_centered', 'all45', 'open', 'centered', False, '2024-01-01'),
        ('nine_open_centered', 'nine', 'open', 'centered', False, '2024-01-01'),
        ('all45_open_eligible', 'all45', 'open', 'centered', True, '2024-01-01'),
        ('nine_open_eligible', 'nine', 'open', 'centered', True, '2024-01-01'),
        ('chronological_2024_selected_open_eligible', 'chronological', 'open', 'centered', True, '2025-01-01'),
    ]
    ready_models = []
    for name, subset_key, target, estimator, training_eligible, start in scenarios:
        scenario = out / name
        model = scenario / 'model'
        model.mkdir(parents=True)
        model_names = subsets[subset_key]
        delay = 1 if target == 'close' else 2
        target_kind = 'close_to_close' if target == 'close' else 'next_open_to_following_open'
        r_path = source / 'r.npy' if target == 'close' else inputs / 'open_targets.npy'
        mask_path = (source / 'training_mask.npy' if target == 'close' else inputs / ('eligible_training_mask.npy' if training_eligible else 'open_training_mask.npy'))
        terminal_path = source / 'terminal_return_mask.npy' if target == 'close' else inputs / 'open_terminal_crossing_mask.npy'
        for file in ['dates.csv', 'tickers.csv', 'tradable_mask.npy', 'nasdaq_membership.parquet', 'daily_bars.parquet', 'exposure_rebuild.json']:
            (model / file).symlink_to((source / file).resolve())
        for file, path in [('X.npy', subset_paths[subset_key]), ('r.npy', r_path), ('training_mask.npy', mask_path), ('terminal_return_mask.npy', terminal_path)]:
            (model / file).symlink_to(path.resolve())
        pd.DataFrame({'factor': model_names}).to_csv(model / 'factor_names.csv', index=False)
        X = np.load(model / 'X.npy', mmap_mode='r')
        r = np.load(model / 'r.npy', mmap_mode='r')
        mask = np.load(model / 'training_mask.npy')
        if estimator == 'baseline':
            f = np.load(source / 'factor_returns.npy')
            ridge = pd.read_csv(source / 'ridge_diagnostics.csv')
        else:
            estimate = legacy.estimate_factor_returns if estimator == 'legacy' else estimate_factor_returns
            f, ridge = estimate(X, r, min_names=30, ridge=1e-4, universe_mask=mask,
                solver='qr', n_jobs=int(params['estimation_workers']), return_diagnostics=True)
            ridge.insert(0, 'date', dates)
        np.save(model / 'factor_returns.npy', f)
        ridge.to_csv(model / 'ridge_diagnostics.csv', index=False)
        predicted = predict_factor_returns(f, method='ewma', lookback=20, ewma_halflife=20, min_periods=5, label_delay_sessions=delay)
        np.save(model / 'f_pred.npy', predicted)
        target_metadata = {'target_return_kind': target_kind, 'label_delay_sessions': delay,
            'formula': 'adjusted_close[t+1]/adjusted_close[t]-1 with retrospective terminal marks' if target == 'close' else 'adjusted_open[t+2]/adjusted_open[t+1]-1 for observed ordinary opens only; no clipping',
            'latest_outcome_observed': 'close[t+1]' if target == 'close' else 'open[t+2]',
            'terminal_labels_used_for_fitting': 0,
            'unknown_outcomes': 'NaN; never imputed to zero for fitting',
            'terminal_event_pnl': 'Execution engine still includes held-event economic values; excluded labels do not delete held trades'}
        save(model / 'target_availability.json', target_metadata)
        description = {'scenario': name, 'feature_set': subset_key, 'factor_names': model_names,
            'joint_refit': estimator != 'baseline', 'estimator': estimator,
            'intercept': 'Unpenalized contemporaneous intercept via exact-row X/y centering; only style slopes forecast' if estimator == 'centered' else 'Frozen original y-only centering',
            'fitting_universe': 'Actual signal-day eligible names before alpha threshold' if training_eligible else 'Saved tradable mask',
            'selection_caveat': 'Full 2024–2025 outcome-selected nine; hindsight diagnostic' if subset_key == 'nine' else ('Purged 2024-only selection; 2025 temporal control, dataset already researched' if subset_key == 'chronological' else 'Full predeclared source schema; researched data'),
            'target_availability': target_metadata,
            'source_model': str(source), 'source_X_sha256': manifest['inputs']['X.npy']}
        save(model / 'model_experiment.json', description)
        save(model / 'corporate_action_rebuild.json', {'mode': name,
            'terminal_label_availability': 'Terminal outcomes with unknown publication timing are excluded from fitting; held event P&L remains included.', 'fitting_terminal_labels': 0})
        # Summaries describe this actual model, without stale source diagnostics.
        model_summary = {'built_at_utc': datetime.now(timezone.utc).isoformat(), 'source_model': str(source),
            'params': dict(params, out_dir=str(model), horizon=1, target_return_kind=target_kind,
                label_delay_sessions=delay, max_abs_forward_return=params.get('max_abs_forward_return') if target == 'close' else None),
            'data_policy': summary['data_policy'], 'fundamentals_link_method': summary.get('fundamentals_link_method', 'historical_cusip'),
            'X': {'shape': list(X.shape), 'sha256': sha256(model / 'X.npy'), 'source': 'Immutable columns of Xv2_final'},
            'r': array_summary('r', r), 'factor_returns': array_summary('factor_returns', f),
            'training_mask': {'true_count': int(mask.sum()), 'finite_label_count': int((mask & np.isfinite(r)).sum())},
            'factor_filtering': {'kept_factors': model_names, 'selection': description['selection_caveat']},
            'target_availability': target_metadata, 'model_experiment': description}
        save(model / 'pipeline_summary.json', model_summary)
        run_cfg = dict(cfg, input_dir=str(model), out_dir=str(scenario / 'backtest'), reports_dir=str(scenario / 'report'),
            daily_bars_path=str(source / 'daily_bars.parquet'), execution_bars_path=str(source / 'daily_bars.parquet'),
            label_delay_sessions=delay, target_return_kind=target_kind, start_date=start)
        save(scenario / 'config.json', run_cfg)
        bt.validate_model_target_availability(model, bt.config_from_dict(run_cfg))
        ready = {'scenario': name, 'model_path': str(model), 'backtest_path': str(scenario / 'backtest'),
            'factor_names': model_names, 'label_delay_sessions': delay, 'target_kind': target_kind,
            'evaluation_start': start, 'evaluation_end': cfg['end_date'],
            'X_sha256': model_summary['X']['sha256'], 'factor_returns_sha256': sha256(model / 'factor_returns.npy'),
            'r_sha256': sha256(model / 'r.npy'), 'training_mask_sha256': sha256(model / 'training_mask.npy')}
        save(scenario / 'MODEL_READY.json', ready)
        ready_models.append(ready)
        save(out / 'models.json', ready_models)
        print('MODEL_READY ' + str(scenario / 'MODEL_READY.json'), flush=True)
        del X, r, mask, f, ridge, predicted
        gc.collect()
    run_saved_backtests(out)
    manifest['source_unchanged'] = all(sha256(source / name) == digest for name, digest in manifest['inputs'].items())
    assert manifest['source_unchanged']
    manifest['models'] = ready_models
    save(out / 'source_manifest.json', manifest)
    print('All frozen diagnostics processed; input source hashes unchanged', flush=True)


def run_saved_backtests(out: Path) -> None:
    """Continue independent scenarios, preserving unavailable terminal outcomes."""
    ready_models = json.loads((out / 'models.json').read_text())
    execution_manifest = {'code': {str(p.relative_to(ROOT)): sha256(p)
        for folder in ['factor_pipeline', 'backtests', 'scripts'] for p in (ROOT / folder).glob('*.py')},
        'started_at_utc': datetime.now(timezone.utc).isoformat(), 'scenarios': []}
    save(out / 'backtest_run_manifest.json', execution_manifest)
    for ready in ready_models:
        scenario = out / ready['scenario']
        if (scenario / 'BACKTEST_COMPLETE.json').exists():
            execution_manifest['scenarios'].append({'scenario': ready['scenario'], 'status': 'already_complete'})
            continue
        if (scenario / 'BACKTEST_BLOCKED.json').exists():
            execution_manifest['scenarios'].append({'scenario': ready['scenario'], 'status': 'already_blocked_unknown_terminal'})
            continue
        try:
            run_backtest(scenario / 'config.json')
        except RuntimeError as error:
            if 'unresolved confirmed delisting terminal value' not in str(error):
                raise
            if (scenario / 'backtest/daily_returns.csv').exists():
                raise RuntimeError('A blocked scenario must not publish partial full-period returns') from error
            events = [{'signal_date': date, 'ticker': ticker} for date, ticker in
                re.findall(r'(\d{4}-\d{2}-\d{2}):([^,\s]+)', str(error))]
            save(scenario / 'BACKTEST_BLOCKED.json', {'scenario': ready['scenario'], 'status': 'incomplete_unknown_terminal_outcome',
                'reason': str(error), 'performance': None, 'sampled_unresolved_events': events,
                'partial_return_csv_published': False,
                'policy': 'No zero/recovery assumption, dropped position, renormalization or full-period performance estimate is substituted.'})
            execution_manifest['scenarios'].append({'scenario': ready['scenario'], 'status': 'blocked_unknown_terminal'})
            print('BACKTEST_BLOCKED ' + str(scenario) + ': ' + str(error), flush=True)
        else:
            save(scenario / 'BACKTEST_COMPLETE.json', {'scenario': ready['scenario'], 'summary': str(scenario / 'backtest/summary.json'),
                'daily_returns_sha256': sha256(scenario / 'backtest/daily_returns.csv'),
                'position_outcomes_sha256': sha256(scenario / 'backtest/position_outcomes.csv')})
            execution_manifest['scenarios'].append({'scenario': ready['scenario'], 'status': 'complete'})
            print('BACKTEST_COMPLETE ' + str(scenario), flush=True)
        save(out / 'backtest_run_manifest.json', execution_manifest)
        gc.collect()
    save(out / 'backtest_run_manifest.json', execution_manifest)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path)
    parser.add_argument('--out-dir', type=Path, required=True)
    parser.add_argument('--legacy-source', type=Path, help='Frozen pre-centering estimation.py')
    parser.add_argument('--config', type=Path)
    parser.add_argument('--protocol', type=Path)
    parser.add_argument('--selection', type=Path)
    parser.add_argument('--resume-backtests', action='store_true', help='Use already saved models; never re-estimate or overwrite finished scenarios')
    args = parser.parse_args()
    if args.resume_backtests:
        run_saved_backtests(args.out_dir.resolve())
    else:
        if any(value is None for value in [args.source, args.legacy_source, args.config, args.protocol, args.selection]):
            parser.error('New builds require --source, --legacy-source, --config, --protocol and --selection')
        run(args.source, args.out_dir, args.legacy_source, args.config, args.protocol, args.selection)
