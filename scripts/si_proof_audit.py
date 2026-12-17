"""Regression audit on the previous SI stress corpus, no neural training required."""
import argparse
from collections import Counter
import json
from pathlib import Path
import random
from types import SimpleNamespace
from ddz_core.actions import ActionKind
from ddz_core.state import Team
from ddz_data.seeds import SeedManifest
from ddz_env.baselines import reasonable_action_index
from ddz_belief.endgame_benchmark import collect,restore
from ddz_hand.proof import from_observation
from ddz_hand.tactical_cases import evaluate_cases
from ddz_quality.counterfactual import sample_world
from si_stress_corpus import stratify

class Reasonable:
    def act(self,obs,rng,epsilon=0.):
        return SimpleNamespace(local_index=reasonable_action_index(obs,rng))

def run(output,run_id=33690,deals=120,cap=30):
    start=SeedManifest(run_id).start("development",offset=400000,count=deals)
    p=Reasonable()
    all_cases=collect(p,p,start,deals,first_only=False)
    cases=stratify(all_cases,cap)
    counts=Counter()
    rows=[]
    for i,f in enumerate(cases):
        e=restore(f)
        obs=e.observe(e.state.current_seat)
        result=from_observation(obs,obs.legal_actions[f.base])
        counts[result.status]+=1
        if f.certified:
            counts["old_witness_cases"]+=1
        if f.certified and f.base not in f.certified:
            counts["old_missed_witness_cases"]+=1
        if result.sequence:
            selected=obs.legal_actions.index(result.sequence[0])
            counts["changed"]+=int(selected!=f.base)
            counts["old_witness_recovered"]+=int(bool(f.certified))
            counts["old_missed_recovered"]+=int(bool(f.certified) and f.base not in f.certified)
            counts["new_witness"]+=int(not f.certified)
            for j in range(8):
                world=sample_world(e,random.Random(700000+i*100+j))
                team=Team.LANDLORD if obs.seat==obs.landlord else Team.FARMERS
                for k,a in enumerate(result.sequence):
                    assert world.state.current_seat==obs.seat and a in world.legal_actions()
                    world.step(a)
                    if k<len(result.sequence)-1:
                        for _ in range(2):
                            legal=world.legal_actions()
                            assert len(legal)==1 and legal[0].kind==ActionKind.PASS
                            world.step(legal[0])
                assert world.state.winner==team and not world.state.hands[obs.seat]
                counts["verified_worlds"]+=1
        else:
            selected=f.base
        rows.append({"seed":f.seed,"digest":f.digest,"tags":f.tags,"old_certified":f.certified,
                     "base":f.base,"selected":selected,"status":result.status,"states":result.states,
                     "sequence":[a.to_dict() for a in result.sequence]})
    gold=evaluate_cases()
    assert all(r["passed"] for r in gold)
    report={"schema":"ddz-si-proof-audit-v1","deals":deals,"cases":len(cases),
            "eligible_positions":len(all_cases),"counts":dict(counts),
            "gold_passed":sum(r["passed"] for r in gold),"gold_total":len(gold),
            "rows":rows,"gold":gold,
            "note":"Targeted regression corpus, correlated positions; eight hypothetical worlds per certificate validate execution, not a statistical win-rate estimate."}
    with Path(output).open("x") as f:
        json.dump(report,f,indent=2)
    print(json.dumps({k:v for k,v in report.items() if k not in ("rows","gold")}))
    return report

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",required=True)
    a=p.parse_args()
    run(a.output)
if __name__=="__main__":
    main()
