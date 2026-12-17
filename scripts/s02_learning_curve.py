"""Run multiple independent V2/V3 training-budget pairs; summarize evidence."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from statistics import mean,stdev
from ddz_data.seeds import SeedManifest

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--run-ids",type=int,nargs="+",default=[82026,82027,82028])
    p.add_argument("--budgets",type=int,nargs="+",default=[1000,10000,100000])
    p.add_argument("--deals",type=int,default=200)
    p.add_argument("--hidden",type=int,default=128)
    p.add_argument("--workers",type=int,default=1)
    p.add_argument("--device",default="cpu")
    p.add_argument("--opponent",type=Path)
    a=p.parse_args()
    if len(set(a.run_ids))!=len(a.run_ids) or len(set(a.budgets))!=len(a.budgets) or min(a.budgets)<1:
        p.error("unique positive budgets and unique run IDs required")
    for seed in a.run_ids:
        SeedManifest(seed)
    a.output.mkdir(parents=True,exist_ok=False)
    rows=[]
    script=Path(__file__).with_name("s01_ablation.py")
    for budget in sorted(a.budgets):
        for seed in a.run_ids:
            folder=a.output/f"n{budget}-seed{seed}"
            cmd=[sys.executable,str(script),"--output",str(folder),"--run-id",str(seed),
                 "--episodes",str(budget),"--deals",str(a.deals),"--hidden",str(a.hidden),
                 "--workers",str(a.workers),"--device",a.device]
            if a.opponent:
                cmd+=["--opponent",str(a.opponent)]
            subprocess.run(cmd,check=True)
            r=json.loads((folder/"report.json").read_text())
            rows.append({"budget":budget,"run_id":seed,"paired":r["paired"],
                         "models":{k:{"score":v["evaluation"]["balanced_score"],
                                      "seconds":v["train_elapsed_s"],
                                      "metrics":v["training_metrics"]} for k,v in r["results"].items()}})
    summary={}
    for budget in sorted(a.budgets):
        values=[r["paired"]["delta"] for r in rows if r["budget"]==budget and r["paired"] is not None]
        summary[str(budget)]={"replicates":len(values),"mean_delta":mean(values) if values else None,
                              "between_seed_sd":stdev(values) if len(values)>1 else None}
    report={"schema":"ddz-s02-learning-curve-v1","split":"development","rows":rows,"summary":summary,
            "note":"Independent run IDs, nested budget prefixes within each run; descriptive between-seed variability, not holdout proof."}
    with (a.output/"summary.json").open("x") as f:
        json.dump(report,f,indent=2)
    print(json.dumps(summary))

if __name__=="__main__":
    main()
