"""Fixed-observation encoding cost and exactness study, no model strength claims."""
import argparse
import json
import random
from pathlib import Path
from time import perf_counter
from ddz_core.actions import ActionKind
from ddz_core.state import Phase
from ddz_core.rules import _all_plays
from ddz_data.seeds import SeedManifest
from ddz_env.environment import DDZEnv
from ddz_env.baselines import reasonable_action_index
from ddz_env import encoding as enc
from ddz_hand import features,exact_features,control

def observations(games,run_id):
    start=SeedManifest(run_id).start("development",count=games)
    for i in range(games):
        env=DDZEnv(start+i)
        rng=random.Random(start+i)
        for _ in range(200):
            if env.done:
                break
            obs=env.current_observation(event_limit=16)
            if obs.phase==Phase.PLAY:
                yield obs
                idx=reasonable_action_index(obs,rng)
            else:
                kind=ActionKind.CALL if obs.phase==Phase.CALL else ActionKind.DECLINE_ROB
                idx=next(j for j,a in enumerate(obs.legal_actions) if a.kind==kind)
            env.step(idx,include_digest=False)
        if not env.done or env.engine.state.winner is None:
            raise RuntimeError("incomplete fixture")

def profile(games=10,run_id=32029):
    if games<1:
        raise ValueError("positive games required")
    obs=list(observations(games,run_id))
    result={}
    for version in (2,3,4,5):
        _all_plays.cache_clear()
        features.hand_summary.cache_clear()
        features._analyzer().clear_cache()
        exact_features.partition_summary.cache_clear()
        control.resources.cache_clear()
        state=getattr(enc,f"encode_observation_v{version}")
        action=getattr(enc,f"encode_action_v{version}")
        n=plays=known=exact=large=large_exact=0
        started=perf_counter()
        for o in obs:
            s=state(o)
            if version>=3:
                exact+=int(s[enc.observation_size_v3()-1])
                if sum(o.own_counts)>10:
                    large+=1
                    large_exact+=int(s[enc.observation_size_v3()-1])
            for a in o.legal_actions:
                v=action(o,a)
                n+=1
                if a.kind==ActionKind.PLAY:
                    plays+=1
                    if version>=3:
                        known+=int(v[enc.action_size_v3()-1])
        elapsed=perf_counter()-started
        result[f"v{version}"]={"decisions":len(obs),"candidates":n,"play_candidates":plays,
            "exact_states":exact if version>=3 else None,"large_states":large if version>=3 else None,
            "large_exact_states":large_exact if version>=3 else None,
            "known_action_losses":known if version>=3 else None,
            "seconds":elapsed,"decisions_per_second":len(obs)/elapsed}
    return {"schema":"ddz-s03-feature-profile-v1","games":games,"run_id":run_id,"models":result,
            "note":"Same fixed play observations for all schemas; caches reset between versions, warm within version. Includes encoding, not network inference/training. Single order and machine; descriptive."}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--games",type=int,default=10)
    p.add_argument("--run-id",type=int,default=32029)
    p.add_argument("--output",required=True,type=Path)
    a=p.parse_args()
    r=profile(a.games,a.run_id)
    with a.output.open("x") as f:
        json.dump(r,f,indent=2)
    print(json.dumps(r))

if __name__=="__main__":
    main()
