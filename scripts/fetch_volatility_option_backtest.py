"""Bounded read-only WRDS inputs for the fixed 2025 H20 option experiment."""
from __future__ import annotations
import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import pandas as pd
import pyarrow.parquet as pq
from sqlalchemy import event
from factor_pipeline.wrds_client import WRDSClient
from scripts.resume_volatility_extension import credential_environment

OUT = ROOT / 'reports/volatility_2025_2026/strategy_diagnostics/option_backtest_2025'

def save_json(name, value):
    (OUT / name).write_text(json.dumps(value, indent=2, default=str, allow_nan=False))

def schema_probe(client):
    tables = client.query("""SELECT n.nspname AS schema_name, c.relname AS table_name,
        has_table_privilege(c.oid, 'SELECT') AS can_select
        FROM pg_catalog.pg_class c JOIN pg_catalog.pg_namespace n ON n.oid=c.relnamespace
        WHERE ((n.nspname='optionm' AND
                 (c.relname LIKE 'sec%%' OR c.relname LIKE '%%name%%' OR c.relname='opprcd2025'))
             OR (n.nspname='comp' AND c.relname IN ('security','sec_history','sec_idhist','sec_idhist_x')))
          AND c.relkind IN ('r','v','m','p')
        ORDER BY n.nspname,c.relname""")
    targets = ['optionm.opprcd2025','optionm.secprd2025','optionm.secnmd','optionm.securd',
               'comp.security','comp.sec_history','comp.sec_idhist']
    schemas = {}
    for table in targets:
        schema = client.query("""SELECT a.attname AS column_name, format_type(a.atttypid,a.atttypmod) AS data_type
            FROM pg_catalog.pg_attribute a
            WHERE a.attrelid=to_regclass(%(table)s) AND a.attnum>0 AND NOT a.attisdropped
            ORDER BY a.attnum""", {'table': table})
        schemas[table] = json.loads(schema.to_json(orient='records'))
    result = {'checked_at_utc': datetime.now(timezone.utc).isoformat(),
              'tables': json.loads(tables.to_json(orient='records')), 'columns': schemas}
    save_json('wrds_schema.json', result)
    print(json.dumps(result, indent=2))

def mapping_probe(client):
    slots=pd.read_csv(OUT/'frozen_cohort_slots.csv',dtype={'security':str})
    gvkeys=tuple(sorted(set(slots.security.str.split('_').str[0])))
    params={'gvkeys':gvkeys,'start':slots.signal_date.min(),'end':slots.exit_date.max()}
    history=client.query("""SELECT gvkey,iid,item,itemvalue,efffrom,effthru
        FROM comp.sec_idhist WHERE gvkey IN %(gvkeys)s
        AND efffrom <= %(end)s AND (effthru IS NULL OR effthru >= %(start)s)
        ORDER BY gvkey,iid,item,efffrom LIMIT 10001""",params)
    if len(history)>10000: raise RuntimeError('Historical identifier safety limit exceeded')
    history.to_csv(OUT/'comp_identifier_history.csv',index=False)
    print('identifier items',history.item.value_counts().to_dict(),flush=True)
    hist=history.loc[history.item.str.upper().eq('CUSIP')].copy()
    hist['security']=hist.gvkey.str.zfill(6)+'_'+hist.iid.str.zfill(2)
    hist['efffrom']=pd.to_datetime(hist.efffrom)
    # Compustat uses 2900-01-01 as an open-ended sentinel, beyond pandas ns range.
    hist['effthru']=pd.to_datetime(hist.effthru.astype(str).where(hist.effthru.astype(str).str[:4].le('2200')),errors='raise')
    hist['cusip8']=hist.itemvalue.str.strip().str[:8]
    valid=hist.cusip8.str.fullmatch('[A-Za-z0-9]{8}').fillna(False)
    hist=hist.loc[valid]
    cusips=tuple(sorted(hist.cusip8.unique()))
    names=client.query("""SELECT secid,effect_date,cusip,ticker,class,issuer,issue,sic
        FROM optionm.secnmd WHERE cusip IN %(cusips)s ORDER BY secid,effect_date LIMIT 20001""",{'cusips':cusips}) if cusips else pd.DataFrame()
    if len(names)>20000: raise RuntimeError('Option names safety limit exceeded')
    secids=tuple(sorted(names.secid.dropna().astype(int).unique())) if len(names) else ()
    if secids:
        names=client.query("""SELECT secid,effect_date,cusip,ticker,class,issuer,issue,sic
            FROM optionm.secnmd WHERE secid IN %(secids)s ORDER BY secid,effect_date LIMIT 20001""",{'secids':secids})
    if len(names)>20000: raise RuntimeError('Full option names safety limit exceeded')
    names.to_csv(OUT/'option_names_history.csv',index=False)
    if len(names):
        names['effect_date']=pd.to_datetime(names.effect_date)
        conflict=names.groupby(['secid','effect_date']).cusip.nunique().gt(1)
        conflicting_secids=set(conflict[conflict].index.get_level_values(0))
    else: conflicting_secids=set()
    current=client.query("""SELECT gvkey,iid,tic,cusip,tpci,dsci,secstat,dldtei
        FROM comp.security WHERE gvkey IN %(gvkeys)s ORDER BY gvkey,iid""",{'gvkeys':gvkeys})
    current.to_csv(OUT/'comp_security_diagnostic_only.csv',index=False)
    records=[]
    for _,s in slots.iterrows():
        r=s.to_dict()
        for role in ['signal','entry','exit']:
            date=pd.Timestamp(s[role+'_date'])
            h=hist.loc[hist.security.eq(s.security)&hist.efffrom.le(date)&(hist.effthru.isna()|hist.effthru.ge(date))]
            values=h.cusip8.unique()
            r[role+'_cusip8']=''
            r[role+'_secid']=None
            r[role+'_mapping_status']='missing_historical_cusip'
            if len(values)==1:
                r[role+'_cusip8']=values[0]
                if len(names):
                    active=names.loc[names.effect_date.le(date)].sort_values(['secid','effect_date']).groupby('secid',as_index=False).tail(1)
                    matched=active.loc[active.cusip.eq(values[0])]
                    candidates=matched.secid.dropna().astype(int).unique()
                    if any(x in conflicting_secids for x in candidates):
                        r[role+'_mapping_status']='ambiguous_same_day_option_history'
                        continue
                else: candidates=[]
                if len(candidates)==1:
                    r[role+'_secid']=int(candidates[0]);r[role+'_mapping_status']='exact_date_valid_cusip8'
                elif len(candidates)>1: r[role+'_mapping_status']='ambiguous_option_secid'
                else: r[role+'_mapping_status']='no_date_valid_option_secid'
            elif len(values)>1: r[role+'_mapping_status']='ambiguous_historical_cusip'
        records.append(r)
    mapped=pd.DataFrame(records)
    mapped.to_csv(OUT/'cohort_identifier_mapping.csv',index=False)
    # Signal-day raw close is frozen before the following-session option quote.
    wanted={(s.security,pd.Timestamp(s.signal_date)) for _,s in slots.iterrows()}
    pieces=[]
    for batch in pq.ParquetFile(ROOT/'data/processed_wrds_2019_2026/daily_bars.parquet').iter_batches(batch_size=32768,columns=['date','ticker','raw_close','ajexdi','dollar_volume','raw_volume']):
        part=batch.to_pandas()
        part=part.loc[part.ticker.isin(slots.security.unique())&part.date.isin(pd.to_datetime(slots.signal_date.unique()))]
        if len(part):
            part=part.loc[[(t,d) in wanted for t,d in zip(part.ticker,part.date)]]
            pieces.append(part)
    signal=pd.concat(pieces,ignore_index=True) if pieces else pd.DataFrame()
    signal.to_csv(OUT/'signal_day_raw_prices.csv',index=False)
    summary={'checked_at_utc':datetime.now(timezone.utc).isoformat(),'slots':len(mapped),
             'historical_items':history.item.value_counts().to_dict(),
             'mapping_counts':{role:mapped[role+'_mapping_status'].value_counts().to_dict() for role in ['signal','entry','exit']},
             'mapping_method':'Compustat sec_idhist CUSIP valid inclusive efffrom..effthru; first8 of issue-specific CUSIP, joined to latest OptionMetrics secnmd history at each timestamp. No current ticker fallback.',
             'source_note':'Compustat current security metadata stored for diagnostics only, never used as historical CUSIP fallback.'}
    save_json('mapping_summary.json',summary)
    print(json.dumps(summary,indent=2))

QUOTE_COLUMNS='secid,date,symbol,symbol_flag,exdate,last_date,cp_flag,strike_price,best_bid,best_offer,volume,open_interest,impl_volatility,delta,gamma,vega,theta,optionid,cfadj,am_settlement,contract_size,ss_flag,forward_price,expiry_indicator,root,suffix'

def entry_quotes(client):
    mapped=pd.read_csv(OUT/'cohort_identifier_mapping.csv',dtype={'security':str})
    secids=tuple(sorted(set(mapped.entry_secid.dropna().astype(int))))
    dates=tuple(sorted(set(mapped.signal_date)|set(mapped.entry_date)|set(mapped.exit_date)))
    stocks=client.query('SELECT secid,date,close,cfadj,open,volume FROM optionm.secprd2025 WHERE secid IN %(secids)s AND date IN %(dates)s ORDER BY secid,date LIMIT 10001',{'secids':secids,'dates':dates}) if secids else pd.DataFrame(columns=['secid','date','close','cfadj','open','volume'])
    if len(stocks)>10000: raise RuntimeError('Stock quote safety limit exceeded')
    stocks.to_csv(OUT/'optionmetrics_stock_quotes.csv',index=False)
    stocks['date']=stocks.date.astype(str)
    price=pd.read_csv(OUT/'signal_day_raw_prices.csv',dtype={'ticker':str})
    price['date']=price.date.astype(str).str[:10]
    mapped['secid']=mapped.entry_secid
    mapped['mapping_status']=mapped.entry_mapping_status
    for idx,s in mapped.iterrows():
        local=price.loc[price.ticker.eq(s.security)&price.date.eq(s.signal_date)]
        mapped.loc[idx,'signal_raw_close']=local.raw_close.iloc[0] if len(local)==1 else float('nan')
        for role in ['signal','entry']:
            found=stocks.loc[stocks.secid.eq(s[role+'_secid'])&stocks.date.eq(s[role+'_date'])]
            mapped.loc[idx,role+'_stock_cfadj']=found.cfadj.iloc[0] if len(found)==1 else float('nan')
            mapped.loc[idx,role+'_optionmetrics_stock_close']=found.close.iloc[0] if len(found)==1 else float('nan')
    mapped.to_csv(OUT/'mapped_slots.csv',index=False)
    print('mapped_slots_ready',len(mapped),'entrymapped',mapped.secid.notna().sum(),flush=True)
    chains=[]
    for cohort,group in mapped.groupby('cohort',sort=True):
        good=group.loc[group.secid.notna()&group.mapping_status.eq('exact_date_valid_cusip8')]
        ids=tuple(sorted(good.secid.astype(int).unique()))
        if not ids:
            print('entrychain',cohort,'no_mapped_secids',flush=True)
            continue
        params={'secids':ids,'date':group.entry_date.iloc[0],'lo':group.expiry_min.iloc[0],'hi':group.expiry_max.iloc[0]}
        quotes=client.query('SELECT '+QUOTE_COLUMNS+' FROM optionm.opprcd2025 WHERE secid IN %(secids)s AND date=%(date)s AND exdate BETWEEN %(lo)s AND %(hi)s ORDER BY secid,exdate,strike_price,cp_flag,optionid LIMIT 50001',params)
        if len(quotes)>50000: raise RuntimeError('Option chain safety limit exceeded')
        quotes['cohort']=cohort
        quotes=quotes.merge(good[['secid','security']],on='secid',how='left',validate='many_to_one')
        quotes.to_csv(OUT/f'entry_chain_cohort_{int(cohort):02d}.csv',index=False)
        chains.append(quotes)
        print('entrychain',cohort,'rows',len(quotes),'secids',quotes.secid.nunique(),flush=True)
    chain=pd.concat(chains,ignore_index=True) if chains else pd.DataFrame(columns=QUOTE_COLUMNS.split(',')+['cohort','security'])
    chain.to_csv(OUT/'entry_option_quotes.csv',index=False)
    save_json('entry_fetch_summary.json',{'checked_at_utc':datetime.now(timezone.utc).isoformat(),'mapped_slots':int(mapped.secid.notna().sum()),'all_slots':len(mapped),'chain_rows':len(chain),'chain_securities':int(chain.secid.nunique()),'stock_rows':len(stocks)})
    print('entry_option_quotes_ready',len(chain),flush=True)

def access_probe(client):
    results=[]
    for table in ['optionm.secnmd','optionm.opprcd2025','optionm.secprd2025']:
        try:
            frame=client.query('SELECT secid FROM '+table+' LIMIT 1')
            results.append({'table':table,'status':'read_succeeded','rows':len(frame)})
        except RuntimeError:
            results.append({'table':table,'status':'read_failed','error':list(client._safe_errors[-1:])})
    save_json('option_table_access_probe.json',results)
    print(json.dumps(results,indent=2),flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--schema',action='store_true')
    p.add_argument('--mapping',action='store_true')
    p.add_argument('--entry-quotes',action='store_true')
    p.add_argument('--access-probe',action='store_true')
    args=p.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    env=credential_environment(os.environ)
    with WRDSClient(wrds_username=env['WRDS_USERNAME'],cache_dir=OUT/'query_cache',use_cache=True,connect_timeout=30) as client:
        client._connect().connection.exec_driver_sql("SET statement_timeout = '45s'")
        client._safe_errors=[]
        def safe_error(ctx):
            err={'exception_type':type(ctx.original_exception).__name__,'sqlstate':getattr(ctx.original_exception,'pgcode',None)}
            client._safe_errors.append(err)
            print('sanitized_database_error',json.dumps(err),flush=True)
        event.listen(client._connect().engine,'handle_error',safe_error)
        if args.schema: schema_probe(client)
        if args.mapping: mapping_probe(client)
        if args.entry_quotes: entry_quotes(client)
        if args.access_probe: access_probe(client)

if __name__=='__main__': main()
