"""V2/V3/V4/V5 matched-budget development pilot; no promotion."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from statistics import mean
from time import perf_counter
from types import SimpleNamespace
from ddz_env.baselines import reasonable_action_index
from ddz_training.trainer import TrainConfig,DMCTrainer
from ddz_eval.league import compare_bundles,load_frozen
from ddz_eval.statistics import paired_interval
from ddz_data.seeds import SeedManifest

SCHEMAS={"v2":"ddz-candidate-mlp-v2","v3":"ddz-candidate-mlp-v3-hand",
         "v4":"ddz-candidate-mlp-v4-exact","v5":"ddz-candidate-mlp-v5-control"}
class Reasonable:
    def act(self,obs,rng,epsilon=0.):
        return SimpleNamespace(local_index=reasonable_action_index(obs,rng))

def run(output,run_ids,episodes,deals,hidden,workers,device,opponent_path=None):
    if min(episodes,deals,hidden,workers)<1 or deals<2 or deals>=10000 or not run_ids or len(set(run_ids))!=len(run_ids):
        raise ValueError("invalid budgets/run IDs")
    output=Path(output)
    output.mkdir(parents=True,exist_ok=False)
    opponent=load_frozen(opponent_path) if opponent_path else Reasonable()
    opponent_hash=hashlib.sha256(Path(opponent_path).read_bytes()).hexdigest() if opponent_path else None
    rows=[]
    for run_id in run_ids:
        manifest=SeedManifest(run_id)
        # Distinct development fixtures from checkpoint-selection interval.
        seed=manifest.start("development",offset=10000,count=deals)
        models={}
        for name,schema in SCHEMAS.items():
            cfg=TrainConfig(seed=run_id,episodes=episodes,hidden=hidden,actor_workers=workers,
                device=device,eval_games=deals,eval_every=episodes,eval_opponent="reasonable",
                model_schema=schema,output=str(output/f"seed{run_id}"/name))
            start=perf_counter()
            metrics=DMCTrainer(cfg).train()
            duration=perf_counter()-start
            path=Path(cfg.output)/"best.weights.pt"
            model=load_frozen(path)
            r=compare_bundles(model,opponent,games=deals,seed=seed,record_outcomes=True)
            models[name]={"config":asdict(cfg),"metrics":metrics,"seconds":duration,
                          "sha256":hashlib.sha256(path.read_bytes()).hexdigest(),"evaluation":r}
        contrasts={}
        for a,b in [("v3","v2"),("v4","v3"),("v5","v4")]:
            if not models[a]["evaluation"]["truncated"] and not models[b]["evaluation"]["truncated"]:
                outcomes=lambda n:[{**r,"opponent":"fixed"} for r in models[n]["evaluation"]["outcomes"]]
                contrasts[f"{a}-{b}"]=paired_interval(outcomes(a),outcomes(b),seed=run_id)
        row={"run_id":run_id,"models":models,"contrasts":contrasts}
        rows.append(row)
        with (output/f"seed{run_id}"/"report.json").open("x") as f:
            json.dump(row,f,indent=2)
    summary={}
    for key in ["v3-v2","v4-v3","v5-v4"]:
        ds=[r["contrasts"][key]["delta"] for r in rows if key in r["contrasts"]]
        summary[key]={"replicates":len(ds),"mean_delta":mean(ds) if ds else None,"deltas":ds}
    report={"schema":"ddz-s03-ablation-v1","split":"development","episodes":episodes,"deals":deals,
            "opponent_sha256":opponent_hash,"opponent":"frozen" if opponent_path else "reasonable",
            "summary":summary,"rows":rows,"note":"Matched episodes and update settings; not equal FLOPs; no holdout."}
    with (output/"summary.json").open("x") as f:
        json.dump(report,f,indent=2)
    print(json.dumps(summary))
    return report

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",required=True)
    p.add_argument("--run-ids",type=int,nargs="+",default=[32026,32027,32028])
    p.add_argument("--episodes",type=int,default=32)
    p.add_argument("--deals",type=int,default=20)
    p.add_argument("--hidden",type=int,default=16)
    p.add_argument("--workers",type=int,default=1)
    p.add_argument("--device",default="cpu")
    p.add_argument("--opponent")
    a=p.parse_args()
    run(a.output,a.run_ids,a.episodes,a.deals,a.hidden,a.workers,a.device,a.opponent)
if __name__=="__main__":
    main()
