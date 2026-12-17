"""Strict paired fixed-auction comparison; abort on ANY rule parity mismatch."""
import argparse
import hashlib
import json
import random
from pathlib import Path
from ddz_core.actions import ActionKind
from ddz_core.state import Phase,Team
from ddz_env.environment import DDZEnv
from ddz_data.seeds import SeedManifest
from ddz_eval.league import load_frozen
from ddz_external.douzero_adapter import choose,infoset,UPSTREAM_COMMIT,RuleParityError

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--candidate",required=True,type=Path)
    for role in ("landlord","landlord-up","landlord-down"):
        p.add_argument("--"+role,required=True,type=Path)
    p.add_argument("--upstream-revision",required=True)
    p.add_argument("--run-id",type=int,default=82026)
    p.add_argument("--deals",type=int,default=100)
    p.add_argument("--holdout",action="store_true")
    p.add_argument("--output",required=True,type=Path)
    a=p.parse_args()
    if a.upstream_revision!=UPSTREAM_COMMIT:
        p.error("use reviewed upstream revision; caller must verify checkout")
    from douzero.evaluation.deep_agent import DeepAgent
    paths={r:getattr(a,r) for r in ("landlord","landlord_up","landlord_down")}
    agents={r:DeepAgent(r,str(path)) for r,path in paths.items()}
    candidate=load_frozen(a.candidate)
    split="holdout" if a.holdout else "development"
    start=SeedManifest(a.run_id).start(split,count=a.deals)
    results=[]
    mismatch=None
    try:
        for deal in range(start,start+a.deals):
            for side in ("landlord","farmers"):
                env=DDZEnv(deal)
                rng=random.Random(deal)
                for _ in range(200):
                    if env.done:
                        break
                    obs=env.current_observation()
                    if obs.phase!=Phase.PLAY:
                        kind=ActionKind.CALL if obs.phase==Phase.CALL else ActionKind.DECLINE_ROB
                        idx=next(i for i,m in enumerate(obs.legal_actions) if m.kind==kind)
                    else:
                        # Check parity for both sides, not just external turns.
                        infoset(obs)
                        ours=(obs.seat==obs.landlord)==(side=="landlord")
                        idx=candidate.act(obs,rng,0.).local_index if ours else choose(obs,agents)
                    env.step(idx,include_digest=False)
                if not env.done or env.engine.state.winner is None:
                    raise RuleParityError("incomplete fixture")
                won=env.engine.state.winner==(Team.LANDLORD if side=="landlord" else Team.FARMERS)
                results.append({"deal_seed":deal,"side":side,"won":int(won)})
    except RuleParityError as exc:
        mismatch=str(exc)
    report={"schema":"ddz-douzero-strict-v1","status":"blocked_parity" if mismatch else "complete",
            "upstream_revision_declared":a.upstream_revision,"split":split,"deals_requested":a.deals,
            "candidate_sha256":hashlib.sha256(a.candidate.read_bytes()).hexdigest(),
            "opponent_sha256":{r:hashlib.sha256(path.read_bytes()).hexdigest() for r,path in paths.items()},
            "completed_fixtures":len(results),"mismatch":mismatch,"outcomes":results,
            "balanced_score":None if mismatch else sum(r["won"] for r in results)/len(results)}
    with a.output.open("x") as f:
        json.dump(report,f,indent=2)
    print(json.dumps({k:v for k,v in report.items() if k!="outcomes"}))
    if mismatch:
        raise SystemExit(2)

if __name__=="__main__":
    main()
