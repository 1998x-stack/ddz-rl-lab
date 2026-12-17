"""Separate targeted regression corpus, not representative statistical sample."""
import argparse
from collections import Counter,defaultdict
from dataclasses import asdict
import json
from pathlib import Path
from types import SimpleNamespace
from ddz_data.seeds import SeedManifest
from ddz_env.baselines import reasonable_action_index
from ddz_belief.endgame_benchmark import collect,restore

class Reasonable:
    def act(self,obs,rng,epsilon=0.):
        return SimpleNamespace(local_index=reasonable_action_index(obs,rng))

def stratify(fixtures,cap):
    """At most one fixture per deal per tag; prefer later eligible positions."""
    if cap<1:
        raise ValueError("positive cap")
    buckets=defaultdict(dict)
    for f in fixtures:
        for tag in f.tags:
            buckets[tag][f.seed]=f
    selected={}
    for tag,group in sorted(buckets.items()):
        for f in list(group.values())[:cap]:
            selected[(f.seed,f.prefix)]=f
    return list(selected.values())

def run(output,run_id,deals,cap):
    start=SeedManifest(run_id).start("development",offset=400000,count=deals)
    p=Reasonable()
    fixtures=collect(p,p,start,deals,first_only=False)
    chosen=stratify(fixtures,cap)
    if not chosen:
        raise RuntimeError("empty corpus")
    for f in chosen:
        restore(f)
    result={"schema":"ddz-si-stress-v1","requested_deals":deals,"eligible_positions":len(fixtures),
            "eligible_deals":len({f.seed for f in fixtures}),"selected_positions":len(chosen),
            "selected_deals":len({f.seed for f in chosen}),
            "all_tags":dict(Counter(t for f in fixtures for t in f.tags)),
            "selected_tags":dict(Counter(t for f in chosen for t in f.tags)),
            "fixtures":[asdict(f) for f in chosen],
            "note":"Targeted reasonable-policy regression corpus, overlapping tags and correlated positions; not used to estimate population win rate. Per-tag cap applies to selection, not final union counts."}
    with Path(output).open("x") as f:
        json.dump(result,f,indent=2)
    print(json.dumps({k:v for k,v in result.items() if k!="fixtures"}))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",required=True)
    p.add_argument("--run-id",type=int,default=33690)
    p.add_argument("--deals",type=int,default=120)
    p.add_argument("--cap",type=int,default=30)
    a=p.parse_args()
    run(a.output,a.run_id,a.deals,a.cap)
if __name__=="__main__":
    main()
