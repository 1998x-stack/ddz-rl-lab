import random
import numpy as np
import pytest
from ddz_core.state import Phase
from ddz_core.actions import ActionKind
from ddz_env.environment import DDZEnv
from ddz_env.baselines import reasonable_action_index
from ddz_quality.counterfactual import sample_world
from ddz_belief.adaptive import select,BeliefBudget
from ddz_belief.likelihood import DIM
from ddz_belief.endgame_search import SearchBudget,decide,eligibility

def start(seed):
    env=DDZEnv(seed)
    while env.current_observation().phase!=Phase.PLAY:
        o=env.current_observation()
        kind=ActionKind.CALL if o.phase==Phase.CALL else ActionKind.DECLINE_ROB
        env.step(next(i for i,a in enumerate(o.legal_actions) if a.kind==kind))
    return env

def fixture(budget):
    for seed in range(20,40):
        env=start(seed)
        rng=random.Random(seed)
        while not env.done:
            o=env.current_observation()
            if eligibility(o,budget)=="eligible":
                return env.engine
            env.step(reasonable_action_index(o,rng))
    pytest.fail("no eligible fixture")

def test_early_adaptive_uniform():
    e=start(21).engine
    o=e.observe(e.state.current_seat)
    p,m=select(o,None,random.Random(1),"adaptive")
    assert m["effective"]=="uniform" and m["posterior_candidates"]==0
    assert np.allclose(p.marginals().sum(2),1.)
    i,r=decide(e,0,mode="uniform")
    assert i==0 and r["rollouts"]==0 and r["status"]=="outside_endgame"

def test_search_no_hidden_truth_or_mutation():
    b=SearchBudget(belief=BeliefBudget(particles=16,min_ess=4),samples=3)
    e=fixture(b)
    before=e.state_digest()
    alt=sample_world(e,random.Random(4))
    for mode in ("uniform","behavior","adaptive"):
        a,r=decide(e,0,weights=np.zeros(DIM),mode=mode,seed=8,budget=b)
        aa,rr=decide(alt,0,weights=np.zeros(DIM),mode=mode,seed=8,budget=b)
        r.pop("elapsed_s");rr.pop("elapsed_s")
        assert (a,r)==(aa,rr)
        assert r["status"]=="searched"
        assert r["rollouts"]==b.samples*len(e.legal_actions())
        assert r["scores"][a]>=r["scores"][0]
        assert e.state_digest()==before

def test_censor_falls_back(monkeypatch):
    b=SearchBudget(samples=2)
    e=fixture(b)
    monkeypatch.setattr("ddz_belief.endgame_search.rollout",lambda *a,**k:None)
    i,r=decide(e,0,mode="uniform",budget=b)
    assert i==0 and r["status"]=="censored" and r["scores"] is None


def test_fixed_auction_not_behavior_evidence():
    from ddz_belief.adaptive import PlayHistory
    from ddz_belief.distribution import Belief
    e=start(21).engine
    obs=e.observe(e.state.current_seat)
    h=PlayHistory(obs)
    left=Belief(h.c).sample_counts(random.Random(1))
    assert h.log_likelihood(left,np.ones(DIM))==0.
    p,m=select(obs,np.ones(DIM),random.Random(2),"behavior",
               BeliefBudget(hidden_limit=34,condition_on_auction=False))
    assert m["effective"]=="uniform" and m["posterior_candidates"]==0
    assert np.allclose(p.marginals(),Belief(h.c).marginals())
