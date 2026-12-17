"""Train/freeze real DMC policies, collect mixed-policy trajectories, compare beliefs."""
import argparse
from collections import defaultdict,Counter
from itertools import product
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import random
from statistics import mean
from time import perf_counter
import numpy as np
import torch
from ddz_core.cards import cards_to_counts
from ddz_core.state import Phase
from ddz_data.seeds import SeedManifest
from ddz_env.environment import DDZEnv
from ddz_training.trainer import DMCTrainer,TrainConfig
from ddz_eval.league import load_frozen
from ddz_belief.likelihood import History,from_observation,design,fit,probabilities
from ddz_belief.constraints import context
from ddz_belief.features import encode
from ddz_belief.dataset import Example
from ddz_belief.model import BeliefNet,conditional_nll
from ddz_belief.distribution import Belief
from ddz_belief.behavior_posterior import infer
from ddz_belief.opponents import Population,infer_population
from ddz_belief.behavior_data import decision_record,write_dataset
from s03_belief_train import tensors
from s03_deep_belief import scores

SCHEMAS={"v2":"ddz-candidate-mlp-v2","v3":"ddz-candidate-mlp-v3-hand",
         "v4":"ddz-candidate-mlp-v4-exact","v5":"ddz-candidate-mlp-v5-control"}
KNOWN=("v2","v3","v4")
NOVEL=("v5",)
EXPLORATION=.10

def frozen_population(output,run_id,episodes,hidden,manifest=None):
    models={}
    metadata={}
    provided=json.loads(Path(manifest).read_text()) if manifest else None
    if provided is not None and set(provided)!=set(SCHEMAS):
        raise ValueError("checkpoint manifest must map v2..v5 to trusted weights")
    for i,(name,schema) in enumerate(SCHEMAS.items()):
        if provided is None:
            cfg=TrainConfig(seed=run_id+i+1,episodes=episodes,hidden=hidden,eval_games=4,
                            eval_every=episodes,history_capacity=0,model_schema=schema,
                            eval_opponent="reasonable",output=str(output/"policies"/name))
            metrics=DMCTrainer(cfg).train()
            path=Path(cfg.output)/"best.weights.pt"
            provenance={"config":asdict(cfg),"metrics":metrics}
        else:
            path=Path(provided[name])
            provenance={"external_trusted_checkpoint":str(path)}
        model=load_frozen(path)
        if model.spec.schema!=schema:
            raise ValueError("checkpoint schema mismatch")
        models[name]=model
        metadata[name]={"schema":schema,"sha256":hashlib.sha256(path.read_bytes()).hexdigest(),**provenance}
    if len({v["sha256"] for v in metadata.values()})!=4:
        raise ValueError("duplicate checkpoints")
    return models,metadata

def assignments(names,games,seed):
    """Random order within complete factorial blocks; permits same-style seats."""
    rng=random.Random(seed)
    block=list(product(names,repeat=3))
    result=[]
    while len(result)<games:
        rng.shuffle(block)
        result.extend(block)
    return result[:games]

def collect(models,names,run_id,split,games,offset=0,training=False,trace=None):
    start=SeedManifest(run_id).start(split,offset=offset,count=games)
    actions=defaultdict(list)
    labels=[]
    eval_rows=[]
    completed=0
    seat_counts=Counter()
    schedule=assignments(names,games,start^0xDBAC)
    for i in range(games):
        env=DDZEnv(start+i)
        rng=random.Random((start+i)^0xDB1203)
        # Randomized factorial blocks avoid artificial mutual exclusion of styles.
        assignment=schedule[i]
        local_actions=[]
        local_labels=[]
        local_eval=[]
        local_trace=[]
        stages=set()
        for _ in range(200):
            if env.done:
                break
            obs=env.current_observation()
            name=assignment[obs.seat]
            # Explicit wrapper: mostly actual frozen greedy policy, uniform support for all actions.
            exploratory=rng.random()<EXPLORATION
            if exploratory:
                idx=rng.randrange(len(obs.legal_actions))
                greedy=(models[name].act(env.current_observation(event_limit=16),random.Random(0),0.).local_index
                        if trace is not None else None)
            else:
                idx=models[name].act(env.current_observation(event_limit=16),rng,0.).local_index
                greedy=idx
            if trace is not None:
                local_trace.append(decision_record(obs,name,idx,greedy,EXPLORATION))
            x=design(from_observation(obs))
            local_actions.append((name,x,idx))
            if obs.phase==Phase.PLAY:
                c=context(obs)
                truth=cards_to_counts(env.engine.state.hands[c.seats[0]])
                if training:
                    local_labels.append(Example(start+i,"landlord" if obs.seat==obs.landlord else "farmer",
                                                name,encode(obs,c),c,truth))
                else:
                    hidden=sum(c.pool)
                    stage="late" if hidden<=10 else "mid" if hidden<=24 else "early"
                    if stage not in stages:
                        stages.add(stage)
                        local_eval.append((start+i,stage,obs,truth,assignment))
            env.step(idx,include_digest=False)
        if env.done and env.engine.state.winner is not None:
            completed+=1
            seat_counts.update(assignment)
            for name,x,idx in local_actions:
                actions[name].append((x,idx))
            labels.extend(local_labels)
            eval_rows.extend(local_eval)
            if trace is not None:
                trace.append({"deal_seed":start+i,"assignment":assignment,"decisions":local_trace})
    if not completed or (training and not labels) or (not training and not eval_rows):
        raise RuntimeError("no completed training/evaluation fixtures")
    meta={"requested":games,"completed":completed,"excluded":games-completed,
          "policy_seats":dict(seat_counts),"actions":{k:len(v) for k,v in actions.items()},
          "direct_labels":len(labels),"evaluation_observations":len(eval_rows)}
    return actions,labels,eval_rows,meta

def train_direct(rows,run_id,epochs):
    torch.manual_seed(run_id)
    net=BeliefNet(32,True)
    opt=torch.optim.Adam(net.parameters(),lr=.001)
    x,f,m,y=tensors(rows,True,"cpu")
    losses=[]
    for _ in range(epochs):
        total=0.
        for idx in torch.randperm(len(x)).split(128):
            loss=conditional_nll(net(x[idx]),f[idx],m[idx],y[idx]).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),5.)
            opt.step()
            total+=float(loss.detach())*len(idx)
        losses.append(total/len(x))
    return net.eval(),losses

def contrast(rows,a,b,seed):
    groups=defaultdict(list)
    for r in rows:
        groups[r["deal"]].append(r["models"][a]["brier"]-r["models"][b]["brier"])
    ds=[mean(v) for v in groups.values()]
    rng=random.Random(seed)
    boot=sorted(mean(rng.choices(ds,k=len(ds))) for _ in range(2000))
    return {"delta":mean(ds),"ci":[boot[50],boot[1950]] if len(ds)>1 else None,"deals":len(ds)}

def evaluate(rows,actions,pooled,pop,direct,seed,particles,seen):
    out=[]
    nll={}
    for name,examples in actions.items():
        nll[name]=mean(float(-np.log(probabilities_from_design(x,pooled)[idx])) for x,idx in examples)
    for j,(deal,stage,obs,truth,assignment) in enumerate(rows):
        h=History(obs)
        active=np.asarray(h.c.free)>0
        if not active.any():
            continue
        prior=Belief(h.c)
        d=direct.predict(obs)
        p=infer(h,pooled,random.Random(seed+j),particles=particles)
        q=infer_population(h,pop,random.Random(seed+j),particles=particles)
        models={k:{**scores(v.marginals()[0],truth,active),"nll":v.nll(truth)}
                for k,v in (("uniform",prior),("direct",d),("pooled",p),("population",q))}
        for name,v in (("pooled",p),("population",q)):
            models[name].update(mode=v.mode,ess=v.ess,fallback=v.fallback)
        # True identity is evaluation label only; never passed to a predictor.
        styles=q_style(pop,h,q,assignment) if seen else []
        out.append({"deal":deal,"stage":stage,"models":models,"style":styles})
    if not out:
        raise RuntimeError("no active-rank evaluation observations")
    names=("uniform","direct","pooled","population")
    def summarize(group):
        result={}
        for n in names:
            vals=[r["models"][n] for r in group]
            exact=[v["nll"] for r,v in zip(group,vals) if r["models"]["pooled"]["mode"]=="exact"]
            result[n]={"brier":mean(v["brier"] for v in vals),"mae":mean(v["mae"] for v in vals),
                       "exact_subset_nll":mean(exact) if exact else None}
            if n in ("pooled","population"):
                result[n]["fallback"]=sum(v["fallback"] for v in vals)
                result[n]["exact"]=sum(v["mode"]=="exact" for v in vals)
        return result
    style=[s for r in out for s in r["style"]]
    return {"observations":len(out),"summary":summarize(out),"pooled_action_nll_by_actual_policy":nll,
            "style_uniform_nll":float(np.log(len(pop.names))) if style else None,
            "style_accuracy":mean(s["correct"] for s in style) if style else None,
            "style_nll":mean(s["nll"] for s in style) if style else None,
            "style_labels":len(style),
            "by_stage":{s:{"observations":len(g),"scores":summarize(g)}
                        for s in ("early","mid","late") if (g:=[r for r in out if r["stage"]==s])},
            "contrasts":{f"{a}-{b}":contrast(out,a,b,seed) for a,b in
                         (("direct","uniform"),("pooled","uniform"),("population","uniform"),("population","pooled"))},
            "rows":out}

def probabilities_from_design(x,w):
    z=x@w
    p=np.exp(z-z.max())
    return p/p.sum()

def q_style(pop,h,q,assignment):
    out=[]
    for s,v in pop.style_marginals(h,q).items():
        i=pop.names.index(assignment[s])
        out.append({"correct":int(np.argmax(v)==i),"nll":float(-np.log(max(1e-15,v[i])))})
    return out

def run(output,run_id,episodes,train_games,dev_games,epochs,particles,hidden,manifest=None):
    if min(episodes,train_games,dev_games,epochs,particles,hidden)<1 or dev_games<2 or particles<2:
        raise ValueError("invalid budgets")
    output=Path(output)
    output.mkdir(parents=True,exist_ok=False)
    start=perf_counter()
    models,metadata=frozen_population(output,run_id,episodes,hidden,manifest)
    trace=[]
    acts,labels,_,tm=collect(models,KNOWN,run_id,"train",train_games,training=True,trace=trace)
    dataset=output/"behavior-train.jsonl.gz"
    write_dataset(dataset,trace,{n:metadata[n]["sha256"] for n in KNOWN},EXPLORATION)
    tm["dataset_sha256"]=hashlib.sha256(dataset.read_bytes()).hexdigest()
    tm["dataset_bytes"]=dataset.stat().st_size
    del trace
    if set(acts)!=set(KNOWN):
        raise RuntimeError("missing training policy")
    pooled,loss=fit([x for a in acts.values() for x in a],epochs=epochs,seed=run_id)
    fitted=[fit(acts[n],epochs=epochs,seed=run_id) for n in KNOWN]
    pop=Population(KNOWN,np.stack([w for w,_ in fitted]))
    direct,dloss=train_direct(labels,run_id,epochs)
    direct.save(output/"direct.pt")
    report={"schema":"ddz-dbi-population-v1","manifest":SeedManifest(run_id).describe(),
            "policies":metadata,"known":list(KNOWN),"unseen":list(NOVEL),
            "exploration":EXPLORATION,"training":tm,"epochs":epochs,"particles":particles,
            "pooled_weights":pooled.tolist(),"population_weights":pop.weights.tolist(),
            "pooled_train_nll":loss,"population_train_nll":{n:l for n,(_,l) in zip(KNOWN,fitted)},
            "direct_train_nll":dloss,"direct_sha256":hashlib.sha256((output/"direct.pt").read_bytes()).hexdigest()}
    for key,names,offset in (("seen",KNOWN,0),("unseen",NOVEL,100000)):
        a,_,r,m=collect(models,names,run_id,"development",dev_games,offset=offset)
        report[key]={"data":m,**evaluate(r,a,pooled,pop,direct,run_id+offset,particles,key=="seen")}
    report["elapsed_s"]=perf_counter()-start
    report["note"]="Development pilot: real trained frozen DMC policies with 10% uniform wrapper; one checkpoint per schema per replicate. V5 excluded from behavior training. Latent styles approximate, not exact opponent policies. No competitive claim."
    with (output/"report.json").open("x") as f:
        json.dump(report,f,indent=2)
    print(json.dumps({"schema":report["schema"],"run_id":run_id,"training":tm,"policy_episodes":episodes,
                      "policy_training":{n:{"sha256":v["sha256"],"episodes_seen":v.get("metrics",{}).get("episodes_seen")} for n,v in metadata.items()},
                      **{k:{a:b for a,b in report[k].items() if a!="rows"} for k in ("seen","unseen")},
                      "elapsed_s":report["elapsed_s"]}))
    return report

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",required=True)
    p.add_argument("--run-id",type=int,default=33226)
    p.add_argument("--policy-episodes",type=int,default=32)
    p.add_argument("--train-games",type=int,default=90)
    p.add_argument("--dev-games",type=int,default=18)
    p.add_argument("--epochs",type=int,default=6)
    p.add_argument("--particles",type=int,default=64)
    p.add_argument("--hidden",type=int,default=16)
    p.add_argument("--checkpoint-manifest",help="JSON v2..v5 paths to locally trusted frozen weights")
    a=p.parse_args()
    run(a.output,a.run_id,a.policy_episodes,a.train_games,a.dev_games,a.epochs,a.particles,a.hidden,a.checkpoint_manifest)
if __name__=="__main__":
    main()
