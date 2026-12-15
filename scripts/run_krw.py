"""Read a verified sigma-data panel. Write only local research outputs."""
from __future__ import annotations
from pathlib import Path
import argparse
import hashlib
import json
import sys

import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from factor_pipeline.krw import study,models,clock_study


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--panel",required=True,type=Path,help="Directory holding aligned.csv and manifest.json")
    p.add_argument("--out",required=True,type=Path,help="Use a fresh directory for each run")
    p.add_argument("--window",type=int,default=126)
    p.add_argument("--start",default="2021-01-01")
    p.add_argument("--end",default="2025-12-31")
    p.add_argument("--no-bootstrap",action="store_true")
    args=p.parse_args()
    meta=json.loads((args.panel/"manifest.json").read_text(encoding="utf-8"))
    csv=args.panel/"aligned.csv"
    if hashlib.sha256(csv.read_bytes()).hexdigest()!=meta["panel_sha256"]:
        p.error("Input digest mismatch")
    panel=pd.read_csv(csv,index_col="date",parse_dates=True)
    runs,stats,skip=study(panel,args.window,args.start,args.end,not args.no_bootstrap)
    args.out.mkdir(exist_ok=False,parents=True)
    stats.to_csv(args.out/"comparison.csv",index=False)
    for key,result in runs.items():
        result.to_csv(args.out/f"{key}.csv")
    clocks,summary=clock_study(panel,args.window,args.start,args.end,not args.no_bootstrap)
    if clocks:
        summary.to_csv(args.out/"matched.csv",index=False)
        for key,result in clocks.items():
            result.to_csv(args.out/f"matched_{key}.csv")
    status={"source":meta,"window":args.window,"start":args.start,"end":args.end,
            "factor_sets":models(panel),"skipped":skip,
            "missing_sources":[name for name,key in [("ECOS","rate_gap"),("KRX","flow"),
                                                    ("CRSP","chips")] if key not in panel],
            "bootstrap":None if args.no_bootstrap else {"draws":2000,"block":20,"seed":20261212}}
    (args.out/"run.json").write_text(json.dumps(status,indent=2,ensure_ascii=False),encoding="utf-8")
    print(stats[stats.period=="all"].round(3).to_string(index=False))
    print("Missing inputs:",status["missing_sources"],"Skipped:",skip)


if __name__=="__main__":
    main()
