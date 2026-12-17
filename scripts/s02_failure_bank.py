"""Verify structural candidates against paired information-set continuations."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from ddz_core.actions import Action
from ddz_core.engine import GameEngine,replay
from ddz_quality.hand_audit import audit_hand_replay
from ddz_quality.counterfactual import compare

def run(directory, *, max_cases=20, samples=128, seed=82026, max_states=2000):
    if min(max_cases,samples,max_states)<1 or samples<2:
        raise ValueError("invalid research limits")
    rows=[]
    seen=set()
    paths=sorted(Path(directory).glob("*.json"))
    if not paths:
        raise ValueError("no replay files")
    inspected=0
    for p in paths:
        if p.is_symlink() or p.stat().st_size>4_000_000:
            raise ValueError("unsafe replay")
        raw=p.read_bytes()
        record=json.loads(raw)
        report=audit_hand_replay(record,game_id=p.stem,max_states=max_states,example_limit=max_cases)
        inspected+=1
        verified=replay(record)
        engine=GameEngine(record["seed"],verified.rules)
        examples={r["step"]:r for r in report["structural_examples"]}
        for step,data in enumerate(record["actions"]):
            if step in examples:
                row=examples[step]
                obs=engine.observe(engine.state.current_seat)
                # Deduplicate observable cases, including public action history.
                key=hashlib.sha256(json.dumps([obs.own_counts,obs.remaining_counts,obs.landlord,obs.seat,
                    obs.public_bottom_counts,obs.played_counts_by_seat,obs.last_play_counts,obs.last_play_seat,
                    [(e.kind,e.actor,e.public.get("counts"),e.public.get("pattern")) for e in obs.public_events],
                    record["rules"],row["chosen"],row["alternative"]],sort_keys=True).encode()).hexdigest()
                if key not in seen:
                    seen.add(key)
                    chosen=Action.from_dict(row["chosen"])
                    alt=Action.from_dict(row["alternative"])
                    result=compare(engine,chosen,alt,samples=samples,seed=seed+len(rows),alpha=.05/max_cases)
                    rows.append({**row,"case_id":key,"source_sha256":hashlib.sha256(raw).hexdigest(),
                                 "rules":record["rules"],"model_ids":record.get("model_ids"),
                                 "counterfactual":result})
                    if len(rows)>=max_cases:
                        break
            engine.step(Action.from_dict(data))
        if len(rows)>=max_cases:
            break
    return {"schema":"ddz-s02-failure-bank-v1","cases":rows,"replays_inspected":inspected,
            "note":"Private review corpus, no expert truth or training split assigned. Bonferroni per-case interval."}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--replay-dir",required=True)
    p.add_argument("--output",required=True)
    p.add_argument("--max-cases",type=int,default=20)
    p.add_argument("--samples",type=int,default=128)
    p.add_argument("--seed",type=int,default=82026)
    p.add_argument("--max-states",type=int,default=2000)
    a=p.parse_args()
    r=run(a.replay_dir,max_cases=a.max_cases,samples=a.samples,seed=a.seed,max_states=a.max_states)
    fd=os.open(a.output,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600)
    with os.fdopen(fd,"w") as f:
        json.dump(r,f,indent=2)
    print(json.dumps({"cases":len(r["cases"]),"inspected":r["replays_inspected"]}))

if __name__=="__main__":
    main()
