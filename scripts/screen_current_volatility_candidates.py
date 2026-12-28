"""Screen all latest research scores with bounded recent-price reads; no refit or network."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'reports/volatility_2025_2026/strategy_diagnostics/current_stock_screen'


def main():
    config = json.loads((ROOT / 'configs/option_candidate_screen.json').read_text())
    rank = pd.read_csv(ROOT / config['ranking_source'])
    assert rank.security.is_unique and rank.date.nunique() == 1
    cutoff = pd.Timestamp(rank.date.iloc[0])
    assert cutoff == pd.Timestamp(config['price_as_of'])
    rank['original_rank'] = np.arange(1, len(rank) + 1)
    ids = set(rank.security)
    source = ROOT / 'data/processed_wrds_2019_2026/daily_bars.parquet'
    pf = pq.ParquetFile(source)
    lower = cutoff - pd.Timedelta(days=65)
    groups = []
    for i in range(pf.num_row_groups):
        s = pf.metadata.row_group(i).column(pf.schema.names.index('date')).statistics
        if s is None or not s.has_min_max or (pd.Timestamp(s.max) >= lower and pd.Timestamp(s.min) <= cutoff):
            groups.append(i)
    pieces = []
    columns = ['date', 'ticker', 'adj_close', 'raw_close', 'market_cap', 'dollar_volume']
    for b in pf.iter_batches(batch_size=32768, row_groups=groups, columns=columns):
        p = b.to_pandas()
        p = p.loc[p.date.between(lower, cutoff) & p.ticker.isin(ids)]
        if len(p):
            pieces.append(p)
    bars = pd.concat(pieces, ignore_index=True)
    assert not bars.duplicated(['date', 'ticker']).any()
    sessions = pd.DatetimeIndex(sorted(bars.date.unique()))[-21:]
    assert len(sessions) == 21 and sessions[-1] == cutoff
    records = []
    for security, group in bars.groupby('ticker', sort=False):
        s = group.set_index('date').reindex(sessions)
        last = s.iloc[-1]
        ret = np.log(s.adj_close.where(s.adj_close > 0)).diff().iloc[1:]
        dollar = s.dollar_volume.iloc[-20:]
        records.append({
            'security': security,
            'last_raw_close': last.raw_close,
            'last_market_cap': last.market_cap,
            'mean_20d_dollar_volume': dollar.mean() if dollar.notna().all() else np.nan,
            'median_20d_dollar_volume': dollar.median() if dollar.notna().all() else np.nan,
            'observed_sessions_last21': int(s.adj_close.gt(0).sum()),
            'observed_returns_last20': int(ret.notna().sum()),
            'zero_return_days_last20': int(ret.eq(0).sum()),
        })
    ranked = rank.merge(pd.DataFrame(records), on='security', how='left', validate='one_to_one')
    checks = {
        'low_price_or_missing': ranked.last_raw_close.ge(config['min_raw_close_usd']),
        'small_market_cap_or_missing': ranked.last_market_cap.ge(config['min_market_cap_usd']),
        'low_mean_dollar_volume_or_missing': ranked.mean_20d_dollar_volume.ge(config['min_mean_20d_dollar_volume_usd']),
        'low_median_dollar_volume_or_missing': ranked.median_20d_dollar_volume.ge(config['min_median_20d_dollar_volume_usd']),
        'low_feature_coverage': ranked.feature_observed_fraction.ge(config['min_feature_observed_fraction']),
        'incomplete_recent_prices': ranked.observed_sessions_last21.eq(21) & ranked.observed_returns_last20.eq(20),
        'too_many_unchanged_closes': ranked.zero_return_days_last20.le(config['max_zero_return_days_last20']),
        'known_corporate_event': ~ranked.security.isin(config['known_current_event_exclusions']),
    }
    ranked['numeric_stock_screen_pass'] = np.logical_and.reduce([c.fillna(False).to_numpy() for c in checks.values()])
    ranked['exclusion_reasons'] = [';'.join(k for k, v in checks.items() if not bool(v.iloc[i])) for i in range(len(ranked))]
    # Metadata can be supplied from cached, verified Compustat security/company rows.
    metadata_path = OUT / 'security_metadata.json'
    if metadata_path.exists():
        metadata = pd.DataFrame(json.loads(metadata_path.read_text())['securities'])
        assert metadata.security.is_unique
        ranked = ranked.merge(metadata, on='security', how='left', validate='one_to_one')
        ranked['security_metadata_pass'] = ranked.security_type_code.isin(config['allowed_security_types'])
        ranked['administrative_active_status_verified'] = ranked.metadata_security_status.eq('A')
    else:
        ranked['security_metadata_pass'] = False
        ranked['company_name'] = None
        ranked['administrative_active_status_verified'] = False
    review_path = OUT / 'corporate_event_review.json'
    review = json.loads(review_path.read_text()) if review_path.exists() else {'securities': {}}
    by_symbol = review['securities']
    ranked['public_event_review_status'] = ranked.symbol.map(lambda x: by_symbol.get(x, {}).get('status', 'not_reviewed'))
    ranked['public_event_review_note'] = ranked.symbol.map(lambda x: by_symbol.get(x, {}).get('note', ''))
    ranked['company_name'] = ranked.symbol.map(lambda x: by_symbol.get(x, {}).get('company_name'))
    ranked['public_event_review_pass'] = ranked.public_event_review_status.isin(['limited_review_no_disqualifying_event_found', 'watch_only'])
    ranked['stock_screen_pass'] = ranked.numeric_stock_screen_pass & ranked.security_metadata_pass & ranked.public_event_review_pass
    for mask, reason in [
        (~ranked.security_metadata_pass, 'security_type_not_allowed_or_unknown'),
        (~ranked.public_event_review_pass, 'event_review_excluded_held_or_not_completed'),
    ]:
        ranked.loc[mask, 'exclusion_reasons'] = ranked.loc[mask, 'exclusion_reasons'].map(lambda x: ';'.join(filter(None, [x, reason])))
    ranked['final_trade_eligibility_verified'] = False
    ranked['option_quotes_verified'] = False
    ranked = ranked.sort_values(['pred_log_expansion', 'security'], ascending=[False, True], kind='stable')
    OUT.mkdir(parents=True, exist_ok=True)
    ranked.to_csv(OUT / 'all_candidates_audit.csv', index=False)
    numeric = ranked.loc[ranked.numeric_stock_screen_pass]
    numeric.head(40).to_csv(OUT / 'numeric_candidates_pending_review.csv', index=False)
    selected = ranked.loc[ranked.stock_screen_pass].head(10).copy()
    selected.insert(0, 'screened_rank', np.arange(1, len(selected) + 1))
    selected.to_csv(OUT / 'screened_top10.csv', index=False)
    summary = {
        'status': 'CURRENT_STOCK_SCREEN_ONLY_OPTIONS_UNVERIFIED',
        'ranking_as_of': str(cutoff.date()),
        'decision_review_date': config['decision_review_date'],
        'rules': config,
        'n_original_candidates': len(ranked),
        'n_numeric_pass': len(numeric),
        'n_numeric_and_type_pass': int((ranked.numeric_stock_screen_pass & ranked.security_metadata_pass).sum()),
        'n_numeric_type_with_public_review': int((ranked.numeric_stock_screen_pass & ranked.security_metadata_pass & ranked.public_event_review_status.ne('not_reviewed')).sum()),
        'n_metadata_verified_pass': int(ranked.stock_screen_pass.sum()),
        'numeric_exclusion_counts_overlapping': {k: int((~v.fillna(False)).sum()) for k, v in checks.items()},
        'original_top10_audit': json.loads(ranked.sort_values('original_rank').head(10).to_json(orient='records')),
        'top10': json.loads(selected.to_json(orient='records')),
        'parquet_row_groups_read': len(groups),
        'parquet_row_groups_total': pf.num_row_groups,
        'historical_filtered_validation_complete': False,
        'old_53_7_percent_applies_to_this_screen': False,
        'option_expected_value_identified': False,
        'administrative_active_status_is_not_verified': True,
        'public_event_review_is_limited_not_exhaustive': True,
        'unreviewed_candidates_do_not_enter_top10': True,
    }
    (OUT / 'screen_summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False))
    print(json.dumps({k: summary[k] for k in ['n_original_candidates','n_numeric_pass','n_metadata_verified_pass','parquet_row_groups_read']}, indent=2))
    print(numeric.head(30)[['symbol','original_rank','last_raw_close','last_market_cap','mean_20d_dollar_volume','median_20d_dollar_volume','pred_geometric_expansion']].to_string(index=False))


if __name__ == '__main__':
    main()
