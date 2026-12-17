"""Weight-free parity survey on reproducible legal play trajectories."""
import argparse
from collections import Counter
import json
import random
from pathlib import Path
from ddz_core.state import Phase
from ddz_core.actions import ActionKind
from ddz_env.environment import DDZEnv
from ddz_env.baselines import reasonable_action_index
from ddz_data.seeds import SeedManifest
from ddz_external.douzero_adapter import infoset,RuleParityError,UPSTREAM_COMMIT

def survey(deals=20,run_id=82029):
    if deals<1:
        raise ValueError("positive deals required")
    seed=SeedManifest(run_id).start("development",count=deals)
    counts=Counter()
    examples=[]
    for i in range(deals):
        env=DDZEnv(seed+i)
        rng=random.Random(seed+i)
        mismatch=False
        for _ in range(200):
            if env.done:
                break
            obs=env.current_observation()
            if obs.phase!=Phase.PLAY:
                kind=ActionKind.CALL if obs.phase==Phase.CALL else ActionKind.DECLINE_ROB
                idx=next(j for j,a in enumerate(obs.legal_actions) if a.kind==kind)
            else:
                counts["play_decisions"]+=1
                try:
                    infoset(obs)
                    counts["parity_passed"]+=1
                except RuleParityError as exc:
                    counts["parity_failed"]+=1
                    mismatch=True
                    if len(examples)<20:
                        examples.append({"deal_offset":i,"step":obs.step_index,
                                         "hand":obs.own_counts,"reason":str(exc)})
                idx=reasonable_action_index(obs,rng)
            env.step(idx,include_digest=False)
        if not env.done or env.engine.state.winner is None:
            raise RuntimeError("incomplete parity fixture")
        counts["complete_games"]+=1
        counts["games_with_mismatch"]+=int(mismatch)
    return {"schema":"ddz-douzero-parity-survey-v1","upstream_revision_expected":UPSTREAM_COMMIT,
            "counts":dict(counts),"examples":examples,
            "note":"Synthetic reasonable-policy trajectories; passing this survey is not proof of universal parity."}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--deals",type=int,default=20)
    p.add_argument("--run-id",type=int,default=82029)
    p.add_argument("--output",required=True,type=Path)
    a=p.parse_args()
    r=survey(a.deals,a.run_id)
    with a.output.open("x") as f:
        json.dump(r,f,indent=2)
    print(json.dumps(r["counts"]))

if __name__=="__main__":
    main()
