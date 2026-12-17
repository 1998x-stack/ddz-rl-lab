"""Generate play-only self-play for a trusted frozen model and audit its decisions."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import random
from ddz_core.actions import ActionKind
from ddz_core.state import Phase
from ddz_data.seeds import SeedManifest
from ddz_env.environment import DDZEnv
from ddz_eval.league import load_frozen
from ddz_quality.hand_audit import audit_directory
from s02_failure_bank import run as failure_bank

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--games",type=int,default=5)
    p.add_argument("--run-id",type=int,default=82030)
    p.add_argument("--max-states",type=int,default=2000)
    p.add_argument("--max-cases",type=int,default=5)
    p.add_argument("--samples",type=int,default=32)
    a=p.parse_args()
    start=SeedManifest(a.run_id).start("development",count=a.games)
    model=load_frozen(a.checkpoint)
    fingerprint=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest()
    a.output.mkdir(parents=True,exist_ok=False,mode=0o700)
    replays=a.output/"replays"
    replays.mkdir(mode=0o700)
    for i in range(a.games):
        env=DDZEnv(start+i)
        rng=random.Random(start+i)
        for _ in range(200):
            if env.done:
                break
            obs=env.current_observation(event_limit=16)
            if obs.phase!=Phase.PLAY:
                kind=ActionKind.CALL if obs.phase==Phase.CALL else ActionKind.DECLINE_ROB
                action=next(j for j,m in enumerate(obs.legal_actions) if m.kind==kind)
            else:
                action=model.act(obs,rng,0.).local_index
            env.step(action,include_digest=False)
        if not env.done or env.engine.state.winner is None:
            raise RuntimeError("incomplete fixture")
        record=env.export_replay()
        record.update(model_ids=[model.spec.schema]*3,model_sha256=[fingerprint]*3,random_bidding=False)
        fd=os.open(replays/f"game-{i:04d}.json",os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
        with os.fdopen(fd,"w") as f:
            json.dump(record,f)
    audit=audit_directory(replays,max_states=a.max_states,example_limit=a.max_cases)
    bank=failure_bank(replays,max_cases=a.max_cases,samples=a.samples,seed=a.run_id,max_states=a.max_states)
    summary={"schema":"ddz-s02-model-audit-v1","model_schema":model.spec.schema,
             "checkpoint_sha256":fingerprint,"games":a.games,
             "roles":audit["roles"],"affected_games_by_role":audit["affected_games_by_role"],
             "tactical_flags":audit["tactical_flags"],"counterfactual_cases":len(bank["cases"]),
             "counterfactual_labels":dict(Counter(x["counterfactual"]["label"] for x in bank["cases"])),
             "note":"Self-play structural signals and reasonable-policy counterfactuals; not strength or causal ground truth."}
    for name,value in [("summary",summary),("audit",audit),("failure-bank",bank)]:
        fd=os.open(a.output/f"{name}.json",os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
        with os.fdopen(fd,"w") as f:
            json.dump(value,f,indent=2)
    print(json.dumps(summary))

if __name__=="__main__":
    main()
