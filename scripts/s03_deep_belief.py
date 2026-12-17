"""Controlled synthetic behavior-likelihood benchmark; not real opponent validation."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
from statistics import mean
from time import perf_counter
import numpy as np
from ddz_core.cards import cards_to_counts
from ddz_core.state import Phase
from ddz_data.seeds import SeedManifest
from ddz_env.environment import DDZEnv
from ddz_belief.likelihood import (FEATURES,TEACHER,SHIFT,History,from_observation,
                                   probabilities,design,fit)
from ddz_belief.distribution import Belief
from ddz_belief.behavior_posterior import infer

def collect(run_id,split,games,weights,offset=0,training=False):
    start=SeedManifest(run_id).start(split,offset=offset,count=games)
    rows=[]
    completed=0
    for i in range(games):
        env=DDZEnv(start+i)
        rng=random.Random((start+i)^0x3B311)
        local=[]
        stages=set()
        for _ in range(200):
            if env.done:
                break
            obs=env.current_observation()
            d=from_observation(obs)
            p=probabilities(d,weights)
            idx=rng.choices(range(len(p)),weights=p,k=1)[0]
            if training:
                local.append((design(d),idx))
            elif obs.phase==Phase.PLAY:
                hidden=sum(obs.remaining_counts)-sum(obs.own_counts)
                stage="late" if hidden<=10 else "mid" if hidden<=24 else "early"
                if stage not in stages:
                    stages.add(stage)
                    label=cards_to_counts(env.engine.state.hands[(obs.seat+1)%3])
                    local.append((start+i,stage,obs,label,design(d),idx))
            env.step(idx,include_digest=False)
        if env.done and env.engine.state.winner is not None:
            rows.extend(local)
            completed+=1
    if not rows:
        raise RuntimeError("no completed observations")
    return rows,{"requested":games,"completed":completed,"excluded":games-completed,"rows":len(rows)}

def scores(p,label,active):
    y=np.array(label)
    return {"brier":float(np.mean(np.sum((p-np.eye(5)[y])**2,axis=1)[active])),
            "mae":float(np.mean(np.abs(p@np.arange(5)-y)[active]))}

def paired(rows,name,seed):
    grouped=defaultdict(list)
    for r in rows:
        grouped[r["deal"]].append(r["models"][name]["brier"]-r["models"]["uniform"]["brier"])
    ds=[mean(v) for v in grouped.values()]
    rng=random.Random(seed)
    boot=sorted(mean(rng.choices(ds,k=len(ds))) for _ in range(2000))
    return {"delta":mean(ds),"ci":[boot[50],boot[1950]] if len(ds)>1 else None,"deals":len(ds)}

def evaluate(rows,learned,truth,seed,particles):
    result=[]
    for j,(deal,stage,obs,label,x,idx) in enumerate(rows):
        h=History(obs)
        prior=Belief(h.c)
        active=np.asarray(h.c.free)>0
        if not active.any():
            continue
        models={"uniform":{**scores(prior.marginals()[0],label,active),"nll":prior.nll(label)}}
        for name,w in (("learned",learned),("oracle_policy",truth)):
            post=infer(h,w,random.Random(seed+j),particles=particles)
            models[name]={**scores(post.marginals()[0],label,active),"nll":post.nll(label),
                          "mode":post.mode,"ess":post.ess,"fallback":post.fallback,
                          "action_nll":float(-np.log(probabilities(from_observation(obs),w)[idx]))}
        result.append({"deal":deal,"stage":stage,"models":models})
    summary={}
    for name in ("uniform","learned","oracle_policy"):
        vals=[r["models"][name] for r in result]
        exact=[v["nll"] for r,v in zip(result,vals) if r["models"]["learned"]["mode"]=="exact"]
        summary[name]={"brier":mean(v["brier"] for v in vals),"mae":mean(v["mae"] for v in vals),
                       "exact_subset_nll":mean(exact) if exact else None}
        if name!="uniform":
            ess=[v["ess"] for v in vals if v["ess"] is not None]
            summary[name].update(exact=sum(v["mode"]=="exact" for v in vals),
                particle=len(ess),mean_ess=mean(ess) if ess else None,
                fallback=sum(v["fallback"] for v in vals),
                action_nll=mean(v["action_nll"] for v in vals))
    by_stage={}
    for stage in ("early","mid","late"):
        group=[r for r in result if r["stage"]==stage]
        if group:
            by_stage[stage]={"observations":len(group),"deals":len({r["deal"] for r in group}),
                **{n:{"brier":mean(r["models"][n]["brier"] for r in group),
                       "mae":mean(r["models"][n]["mae"] for r in group)} for n in ("uniform","learned","oracle_policy")}}
    return {"observations":len(result),"summary":summary,"by_stage":by_stage,
            "contrasts":{n:paired(result,n,seed) for n in ("learned","oracle_policy")},
            "rows":result}

def run(output,run_id,train_games,dev_games,epochs,particles):
    if min(train_games,dev_games,epochs,particles)<1 or dev_games<2 or particles<2:
        raise ValueError("invalid experiment budgets")
    output=Path(output)
    output.mkdir(parents=True,exist_ok=False)
    start=perf_counter()
    train,tm=collect(run_id,"train",train_games,TEACHER,training=True)
    w,losses=fit(train,epochs=epochs,seed=run_id)
    dev,dm=collect(run_id,"development",dev_games,TEACHER)
    shift,sm=collect(run_id,"development",dev_games,SHIFT,offset=100000)
    report={"schema":"ddz-deep-belief-v1","manifest":SeedManifest(run_id).describe(),
        "training":tm,"development_data":dm,"shift_data":sm,"features":list(FEATURES),
        "learned_weights":w.tolist(),"teacher_weights":TEACHER.tolist(),"shift_weights":SHIFT.tolist(),
        "train_action_nll":losses,"particles":particles,"epochs":epochs,
        "development":evaluate(dev,w,TEACHER,run_id,particles),
        "policy_shift":evaluate(shift,w,SHIFT,run_id+100000,particles),
        "note":"Synthetic known-policy experiment, rank abstraction, exact or approximate posterior; fixed 10% uniform shrinkage, ESS<8 fallback. Development only; no competitive claim."}
    report["elapsed_s"]=perf_counter()-start
    with (output/"report.json").open("x") as f:
        json.dump(report,f,indent=2)
    print(json.dumps({k:v for k,v in report.items() if k not in ("development","policy_shift","manifest")}|
                     {k:{a:b for a,b in report[k].items() if a!="rows"} for k in ("development","policy_shift")}))
    return report

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",required=True)
    p.add_argument("--run-id",type=int,default=33126)
    p.add_argument("--train-games",type=int,default=100)
    p.add_argument("--dev-games",type=int,default=12)
    p.add_argument("--epochs",type=int,default=8)
    p.add_argument("--particles",type=int,default=96)
    a=p.parse_args()
    run(a.output,a.run_id,a.train_games,a.dev_games,a.epochs,a.particles)
if __name__=="__main__":
    main()
