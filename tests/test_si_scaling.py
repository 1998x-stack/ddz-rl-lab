import random
from types import SimpleNamespace
from ddz_env.baselines import reasonable_action_index
from ddz_belief.endgame_benchmark import collect,restore,annotate
from ddz_belief.search_scaling import curve,choose
from ddz_quality.counterfactual import sample_world

class Reasonable:
    def act(self,o,rng,epsilon=0.):
        return SimpleNamespace(local_index=reasonable_action_index(o,rng))

def test_fixture_replay_and_nested_search():
    p=Reasonable()
    fs=collect(p,p,200,12)
    assert fs
    f=fs[0]
    e=restore(f)
    assert e.state_digest()==f.digest
    assert annotate(e.observe(e.state.current_seat),f.base)==(f.tags,f.certified,f.losses)
    a=curve(e,f.base,[2,4],seed=12)
    b=curve(e,f.base,[2],seed=12)
    c=curve(sample_world(e,random.Random(1)),f.base,[2,4],seed=12)
    for x in (a[2],b[2],c[2],a[4],c[4]):
        x.pop("elapsed_ms")
    assert a[2]==b[2]==c[2] and a[4]==c[4]
    assert a[4]["rollouts"]==4*len(e.legal_actions())
    assert e.state_digest()==f.digest

def test_baseline_threshold():
    assert choose([.5,.5],1)==1
    assert choose([.6,.5],1)==1
    assert choose([.75,.5],1)==0
