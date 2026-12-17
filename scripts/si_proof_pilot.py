"""Proof-first and sequential-budget pilot with separate fixed-state reference."""
import argparse
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
from statistics import mean
from ddz_data.seeds import SeedManifest
from ddz_hand.tactical_cases import evaluate_cases
from ddz_belief.endgame_benchmark import collect,restore
from ddz_belief.search_scaling import curve
from ddz_belief.adaptive_search import AdaptiveBudget,decide
from ddz_belief.endgame_search import SearchBudget
from dbi_population import frozen_population
from dbi_endgame import evaluate
from ddz_eval.statistics import paired_interval

def run(output,run_id,episodes,deals,match_deals,hidden,manifest=None):
    output=Path(output)
    output.mkdir(parents=True,exist_ok=False)
    gold=evaluate_cases()
    if not all(r["passed"] for r in gold):
        raise AssertionError("constructed tactical regression failure")
    models,metadata=frozen_population(output,run_id,episodes,hidden,manifest)
    cfg=AdaptiveBudget()
    start=SeedManifest(run_id).start("development",offset=500000,count=deals)
    fixtures=collect(models["v4"],models["v5"],start,deals)
    if len(fixtures)<2:
        raise RuntimeError("insufficient fixed-state fixtures")
    rows=[]
    for j,f in enumerate(fixtures):
        e=restore(f)
        seed=run_id*100000+j
        ref=curve(e,f.base,[96],seed=seed+10000,continuation=models["v5"])[96]["scores"]
        fixed=curve(e,f.base,[64],seed=seed)[64]
        arms={"baseline":{"selected_index":f.base,"rollouts":0,"samples":0,"status":"baseline","elapsed_s":0.},
              "fixed64":{"selected_index":fixed["chosen"],"rollouts":fixed["rollouts"],"samples":64,"status":"fixed","elapsed_s":fixed["elapsed_ms"]/1000}}
        for name,proof,adaptive in (("proof_only",True,False),("adaptive_only",False,True),("hybrid",True,True)):
            _,arms[name]=decide(e,f.base,seed=seed,config=cfg,proof=proof,adaptive=adaptive)
        for v in arms.values():
            idx=v["selected_index"]
            v.update(reference_value=ref[idx],reference_gain=ref[idx]-ref[f.base],changed=int(idx!=f.base))
        rows.append({"fixture":asdict(f),"reference_scores":ref,"arms":arms})
    summary={}
    for name in rows[0]["arms"]:
        a=[r["arms"][name] for r in rows]
        summary[name]={"reference_value":mean(v["reference_value"] for v in a),"reference_gain":mean(v["reference_gain"] for v in a),
                       "rollouts":sum(v["rollouts"] for v in a),"mean_samples":mean(v["samples"] for v in a),
                       "changed":sum(v["changed"] for v in a),"statuses":dict(Counter(v["status"] for v in a)),
                       "p50_ms":sorted(v["elapsed_s"]*1000 for v in a)[len(a)//2]}
    report={"schema":"ddz-si-proof-v1","run_id":run_id,"gold":gold,"fixtures":len(rows),"attempted_deals":deals,
            "policy_metadata":metadata,"config":asdict(cfg),"summary":summary,"rows":rows}
    if match_deals:
        arms={}
        for name in ("baseline","fixed64","proof_only","adaptive_only","hybrid"):
            decision=None
            mode="baseline" if name=="baseline" else "uniform"
            if name in ("proof_only","adaptive_only","hybrid"):
                def decision(e,i,seed,which=name):
                    return decide(e,i,seed=seed,config=cfg,proof=which!="adaptive_only",adaptive=which!="proof_only")
            arms[name]=evaluate(models["v4"],models["v5"],None,run_id,match_deals,SearchBudget(samples=64),mode,
                                opponent_name="v5",offset=600000,decision=decision)
        report["matches"]={"deals":match_deals,"arms":arms,"contrasts":{n:paired_interval(a["outcomes"],arms["baseline"]["outcomes"],seed=run_id) for n,a in arms.items() if n!="baseline"}}
    report["note"]="Development pilot; synthetic local gold fixtures are not reachable full games; fixed-state reference is policy-conditional, not optimal; finite-look bounds concern simulated returns only."
    with (output/"report.json").open("x") as f:
        json.dump(report,f,indent=2)
    compact={k:v for k,v in report.items() if k not in ("rows","policy_metadata","gold","matches")}
    compact["gold_passed"]=sum(r["passed"] for r in gold)
    if "matches" in report:
        compact["matches"]={**report["matches"],"arms":{n:{k:v for k,v in a.items() if k!="outcomes"} for n,a in report["matches"]["arms"].items()}}
    print(json.dumps(compact))
    return report

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",required=True)
    p.add_argument("--run-id",type=int,default=33726)
    p.add_argument("--policy-episodes",type=int,default=32)
    p.add_argument("--deals",type=int,default=24)
    p.add_argument("--match-deals",type=int,default=8)
    p.add_argument("--hidden",type=int,default=16)
    p.add_argument("--checkpoint-manifest")
    a=p.parse_args()
    run(a.output,a.run_id,a.policy_episodes,a.deals,a.match_deals,a.hidden,a.checkpoint_manifest)
if __name__=="__main__":
    main()
