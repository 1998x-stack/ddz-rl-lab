"""Matched fixed-state search-budget and continuation-policy pilot."""
import argparse
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
from statistics import mean
import random
from ddz_data.seeds import SeedManifest
from ddz_belief.endgame_benchmark import collect,restore
from ddz_belief.search_scaling import curve
from dbi_population import frozen_population
from dbi_endgame import evaluate
from ddz_belief.endgame_search import SearchBudget
from ddz_eval.statistics import paired_interval

def paired(values,seed):
    rng=random.Random(seed)
    b=sorted(mean(rng.choices(values,k=len(values))) for _ in range(2000))
    return {"delta":mean(values),"ci":[b[50],b[1950]] if len(values)>1 else None,"deals":len(values)}

def summarize(rows,budgets,seed):
    result={}
    for name in ("reasonable","dmc"):
        result[name]={}
        for n in budgets:
            items=[r["arms"][name][str(n)] for r in rows]
            times=sorted(x["elapsed_ms"] for x in items)
            gold=[x for x,r in zip(items,rows) if r["fixture"]["certified"]]
            result[name][str(n)]={"cases":len(items),"reference_value":mean(x["reference_value"] for x in items),
                "reference_regret":mean(x["reference_regret"] for x in items),
                "reference_gain":mean(x["reference_gain"] for x in items),
                "gain_interval":paired([x["reference_gain"] for x in items],seed),
                "changed":sum(x["changed"] for x in items),"certified_cases":len(gold),
                "certified_hits":sum(x["certified_hit"] for x in gold),
                "rollouts":sum(x["rollouts"] for x in items),
                "p50_ms":times[len(times)//2],"p95_ms":times[min(len(times)-1,int(.95*len(times)))]}
    contrasts={str(n):paired([r["arms"]["dmc"][str(n)]["reference_value"]-r["arms"]["reasonable"][str(n)]["reference_value"] for r in rows],seed) for n in budgets}
    return result,contrasts

def run(output,run_id,episodes,deals,budgets,reference_samples,hidden,manifest=None,match_deals=8):
    if min(episodes,deals,hidden,reference_samples)<1 or deals<2 or reference_samples<=max(budgets):
        raise ValueError("reference budget must exceed selection budgets")
    output=Path(output)
    output.mkdir(parents=True,exist_ok=False)
    models,metadata=frozen_population(output,run_id,episodes,hidden,manifest)
    start=SeedManifest(run_id).start("development",offset=200000,count=deals)
    fixtures=collect(models["v4"],models["v5"],start,deals)
    if len(fixtures)<2:
        raise RuntimeError("insufficient eligible fixtures")
    rows=[]
    for j,f in enumerate(fixtures):
        e=restore(f)
        # Reference uses separate random stream and unseen frozen V5 for all seats.
        # It is a noisy policy-conditional score, not a perfect-play oracle.
        ref=curve(e,f.base,[reference_samples],seed=run_id*100000+10000+j,
                  continuation=models["v5"])[reference_samples]["scores"]
        arms={}
        for name,policy in (("reasonable",None),("dmc",models["v4"])):
            c=curve(e,f.base,budgets,seed=run_id*100000+j,continuation=policy)
            arms[name]={}
            for n,x in c.items():
                k=x["chosen"]
                arms[name][str(n)]={**x,"reference_value":ref[k],"reference_regret":max(ref)-ref[k],
                    "reference_gain":ref[k]-ref[f.base],"changed":int(k!=f.base),
                    "certified_hit":int(k in f.certified)}
        rows.append({"fixture":asdict(f),"reference_scores":ref,"arms":arms})
    summary,contrasts=summarize(rows,budgets,run_id)
    report={"schema":"ddz-si-scaling-v1","run_id":run_id,"manifest":SeedManifest(run_id).describe(),
        "policy_metadata":metadata,"policy_episodes":episodes,"requested_deals":deals,"fixtures":len(rows),
        "no_eligible_fixture":deals-len(rows),"tags":dict(Counter(t for f in fixtures for t in f.tags)),
        "budgets":list(budgets),"reference_samples":reference_samples,
        "baseline_reference_value":mean(r["reference_scores"][r["fixture"]["base"]] for r in rows),
        "baseline_certified_hits":sum(f.base in f.certified for f in fixtures),
        "summary":summary,"dmc_minus_reasonable":contrasts,"rows":rows,
        "note":"Fixed-state development only; uniform posterior, identical selection draws across continuations, independent V5 reference draws. Reference regret is noisy and policy-conditional, not optimal regret or actual win rate. Tags overlap; missing certificate is not proof of failure."}
    if match_deals:
        if match_deals<2:
            raise ValueError("at least two match deals")
        # Independent full-game cohort; both sides on same deals for every arm.
        args=dict(opponent_name="v5",offset=300000)
        base=evaluate(models["v4"],models["v5"],None,run_id,match_deals,SearchBudget(),
                      "baseline",**args)
        matches={"baseline":base}
        for name,p in (("reasonable",None),("dmc",models["v4"])):
            for n in (budgets[0],budgets[-1]):
                matches[f"{name}-{n}"]=evaluate(models["v4"],models["v5"],None,run_id,match_deals,
                        SearchBudget(samples=n),"uniform",continuation=p,**args)
        pairs=[(k,"baseline") for k in matches if k!="baseline"]
        pairs.extend((f"dmc-{n}",f"reasonable-{n}") for n in (budgets[0],budgets[-1]))
        pairs.extend((f"{name}-{budgets[-1]}",f"{name}-{budgets[0]}") for name in ("reasonable","dmc"))
        report["matches"]={"deals":match_deals,"arms":matches,
            "contrasts":{f"{a}_vs_{b}":paired_interval(matches[a]["outcomes"],matches[b]["outcomes"],seed=run_id) for a,b in pairs}}
    with (output/"report.json").open("x") as f:
        json.dump(report,f,indent=2)
    compact={k:v for k,v in report.items() if k not in ("rows","policy_metadata","manifest","matches")}
    if "matches" in report:
        m=report["matches"]
        compact["matches"]={**m,"arms":{k:{a:b for a,b in v.items() if a!="outcomes"} for k,v in m["arms"].items()}}
    print(json.dumps(compact))
    return report

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",required=True)
    p.add_argument("--run-id",type=int,default=33626)
    p.add_argument("--policy-episodes",type=int,default=32)
    p.add_argument("--deals",type=int,default=18)
    p.add_argument("--budgets",type=int,nargs="+",default=[8,16,32,64])
    p.add_argument("--reference-samples",type=int,default=96)
    p.add_argument("--hidden",type=int,default=16)
    p.add_argument("--checkpoint-manifest")
    p.add_argument("--match-deals",type=int,default=8,help="0 skips separate full-game ablation")
    a=p.parse_args()
    run(a.output,a.run_id,a.policy_episodes,a.deals,a.budgets,a.reference_samples,a.hidden,a.checkpoint_manifest,a.match_deals)
if __name__=="__main__":
    main()
