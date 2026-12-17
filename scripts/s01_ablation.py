"""Matched-budget V2 vs V3-hand training and paired frozen-opponent evaluation.

Default is a tiny smoke, not a claim of skill. Use separate run IDs for
replications. Holdout must be explicitly requested after protocol freeze.
"""
import argparse
from dataclasses import asdict
import json
import hashlib
from pathlib import Path
from time import perf_counter
from ddz_training.trainer import TrainConfig,DMCTrainer
from ddz_data.seeds import SeedManifest
from ddz_eval.league import load_frozen,compare_bundles
from ddz_eval.statistics import paired_interval

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--run-id",type=int,default=62026)
    p.add_argument("--episodes",type=int,default=10)
    p.add_argument("--deals",type=int,default=10)
    p.add_argument("--hidden",type=int,default=32)
    p.add_argument("--workers",type=int,default=1)
    p.add_argument("--device",default="cpu")
    p.add_argument("--opponent",type=Path,help="trusted frozen inference checkpoint; otherwise random")
    p.add_argument("--holdout",action="store_true")
    args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    manifest=SeedManifest(args.run_id)
    split="holdout" if args.holdout else "development"
    seed=manifest.start(split,count=args.deals)
    opponent=load_frozen(args.opponent) if args.opponent else None
    results={}
    for name,schema in [("v2","ddz-candidate-mlp-v2"),("hand","ddz-candidate-mlp-v3-hand")]:
        cfg=TrainConfig(seed=args.run_id,episodes=args.episodes,hidden=args.hidden,
            actor_workers=args.workers,device=args.device,eval_games=args.deals,
            eval_every=max(1,args.episodes),eval_opponent="reasonable",
            model_schema=schema,output=str(args.output/name))
        start=perf_counter()
        metrics = DMCTrainer(cfg).train()
        elapsed=perf_counter()-start
        model=load_frozen(Path(cfg.output)/"best.weights.pt")
        r=compare_bundles(model,opponent,games=args.deals,seed=seed,record_outcomes=True)
        weight_path=Path(cfg.output)/"best.weights.pt"
        metadata=json.loads(weight_path.with_suffix(".pt.json").read_text())
        results[name]={"config":asdict(cfg),"train_elapsed_s":elapsed,"training_metrics":metrics,
                       "checkpoint_sha256":metadata["sha256"],"evaluation":r}
    # statistics API clusters by deal and opponent; both variants share fixtures.
    rows=lambda name:[{**r,"opponent":"frozen"} for r in results[name]["evaluation"]["outcomes"]]
    paired=None
    if args.deals >= 2 and all(v["evaluation"]["truncated"]==0 for v in results.values()):
        paired=paired_interval(rows("hand"),rows("v2"),draws=2000,seed=args.run_id)
    report={"schema":"ddz-s01-ablation-v1","seed_manifest":manifest.describe(),"split":split,
        "opponent":str(args.opponent) if args.opponent else "random",
        "opponent_sha256":hashlib.sha256(args.opponent.read_bytes()).hexdigest() if args.opponent else None,
        "results":results,"paired":paired,
        "note":"One paired training run; same episode/update budget, not identical compute or parameters. No promotion."}
    with (args.output/"report.json").open("x") as f:
        json.dump(report,f,indent=2)
    print(json.dumps({"split":split,"paired":paired}))

if __name__=="__main__":
    main()
