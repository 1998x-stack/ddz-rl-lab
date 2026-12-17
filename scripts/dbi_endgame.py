"""Matched whole-game search evaluation, with identical frozen base and opponent."""
import argparse
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
import random
from statistics import mean
from time import perf_counter
from ddz_core.actions import ActionKind
from ddz_core.state import Phase,Team
from ddz_data.seeds import SeedManifest
from ddz_env.environment import DDZEnv
from ddz_eval.statistics import paired_interval
from ddz_belief.likelihood import fit
from ddz_belief.adaptive import BeliefBudget
from ddz_belief.endgame_search import SearchBudget,decide
from dbi_population import frozen_population,collect,KNOWN

MODES=("baseline","uniform","behavior","adaptive")

def evaluate(base,opponent,weights,run_id,deals,budget,mode,*,opponent_name,offset=0,continuation=None,decision=None):
    start=SeedManifest(run_id).start("development",offset=offset,count=deals)
    outcomes=[]
    counts=Counter()
    effective=Counter()
    latency=[]
    started=perf_counter()
    for i in range(deals):
        for side in ("landlord","farmers"):
            env=DDZEnv(start+i)
            # No true deal seed passed to search; independent algorithm RNG streams.
            rngs=[random.Random((run_id*1000003+i*101+s)^0xC20) for s in range(3)]
            search_rng=random.Random((run_id*2000003+i*113+int(side=="farmers"))^0xD810)
            for _ in range(200):
                if env.done:
                    break
                obs=env.current_observation(event_limit=16)
                if obs.phase!=Phase.PLAY:
                    # Identical fixed auction for all arms, isolate play skill.
                    kind=ActionKind.CALL if obs.phase==Phase.CALL else ActionKind.DECLINE_ROB
                    idx=next(j for j,a in enumerate(obs.legal_actions) if a.kind==kind)
                else:
                    ours=(obs.seat==obs.landlord)==(side=="landlord")
                    idx=(base if ours else opponent).act(obs,rngs[obs.seat],0.).local_index
                    if ours:
                        counts["our_decisions"]+=1
                        search_seed=search_rng.getrandbits(48)
                        if mode!="baseline":
                            chosen,m=(decide(env.engine,idx,weights=weights,mode=mode,seed=search_seed,budget=budget,continuation=continuation)
                                      if decision is None else decision(env.engine,idx,search_seed))
                            counts[m["status"]]+=1
                            counts["rollouts"]+=m["rollouts"]
                            if m["belief"]:
                                effective[m["belief"]["effective"]]+=1
                                counts["belief_fallbacks"]+=int(m["belief"]["fallback"])
                            if m["samples"] or m["status"]=="certified":
                                latency.append(m["elapsed_s"])
                            counts["changed"]+=int(chosen!=idx)
                            idx=chosen
                env.step(idx,include_digest=False)
            if not env.done or env.engine.state.truncated or env.engine.state.winner is None:
                raise RuntimeError("incomplete evaluation fixture; no partial win-rate report")
            won=env.engine.state.winner==(Team.LANDLORD if side=="landlord" else Team.FARMERS)
            outcomes.append({"deal_seed":start+i,"side":side,"opponent":opponent_name,"won":int(won)})
    times=sorted(latency)
    return {"balanced_score":mean(r["won"] for r in outcomes),
            "role_win_rate":{s:mean(r["won"] for r in outcomes if r["side"]==s) for s in ("landlord","farmers")},
            "counts":dict(counts),"effective_belief":dict(effective),
            "search_p50_ms":times[len(times)//2]*1000 if times else None,
            "search_p95_ms":times[min(len(times)-1,int(.95*len(times)))]*1000 if times else None,
            "seconds":perf_counter()-started,"outcomes":outcomes}

def run(output,run_id,episodes,train_games,deals,samples,particles,hidden,manifest=None):
    if min(episodes,train_games,deals,samples,particles,hidden)<1 or min(deals,samples,particles)<2:
        raise ValueError("invalid experiment budgets")
    output=Path(output)
    output.mkdir(parents=True,exist_ok=False)
    models,metadata=frozen_population(output,run_id,episodes,hidden,manifest)
    acts,_,_,training=collect(models,KNOWN,run_id,"train",train_games,training=True)
    weights,losses=fit([x for values in acts.values() for x in values],epochs=6,seed=run_id)
    budget=SearchBudget(belief=BeliefBudget(particles=particles,min_ess=min(8,particles),condition_on_auction=False),samples=samples)
    results={}
    # Known and unseen opponent comparisons use disjoint deals. Base is V4.
    for opponent_name,offset in (("v2",0),("v5",100000)):
        arms={m:evaluate(models["v4"],models[opponent_name],weights,run_id,deals,budget,m,
                         opponent_name=opponent_name,offset=offset) for m in MODES}
        contrasts={f"{a}-{b}":paired_interval(arms[a]["outcomes"],arms[b]["outcomes"],seed=run_id)
                   for a,b in (("uniform","baseline"),("behavior","uniform"),("adaptive","uniform"),("adaptive","baseline"))}
        results[opponent_name]={"arms":arms,"contrasts":contrasts}
    report={"schema":"ddz-dbi-endgame-v1","run_id":run_id,"manifest":SeedManifest(run_id).describe(),
            "policy_episodes":episodes,"policy_metadata":metadata,"training":training,"weights":weights.tolist(),
            "action_train_nll":losses,"budget":asdict(budget),"deals_per_opponent":deals,
            "base":"v4","continuation":"reasonable","results":results,
            "note":"Development only. Fixed auction excluded from behavior evidence, greedy frozen competitors, behavior model trained with 10% exploration wrapper (policy shift). Both farmers use same candidate arm. Root rollout search; no perfect information minimax, no holdout."}
    with (output/"report.json").open("x") as f:
        json.dump(report,f,indent=2)
    print(json.dumps({k:v for k,v in report.items() if k not in ("policy_metadata","manifest","results")}|
        {"results":{n:{"arms":{m:{k:v for k,v in a.items() if k!="outcomes"} for m,a in r["arms"].items()},
                        "contrasts":r["contrasts"]} for n,r in results.items()}}))
    return report

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",required=True)
    p.add_argument("--run-id",type=int,default=33426)
    p.add_argument("--policy-episodes",type=int,default=32)
    p.add_argument("--train-games",type=int,default=90)
    p.add_argument("--deals",type=int,default=12)
    p.add_argument("--samples",type=int,default=12)
    p.add_argument("--particles",type=int,default=64)
    p.add_argument("--hidden",type=int,default=16)
    p.add_argument("--checkpoint-manifest")
    a=p.parse_args()
    run(a.output,a.run_id,a.policy_episodes,a.train_games,a.deals,a.samples,a.particles,a.hidden,a.checkpoint_manifest)
if __name__=="__main__":
    main()
