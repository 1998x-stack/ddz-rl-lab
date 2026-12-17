import random
import numpy as np
import pytest
from ddz_core.actions import ActionKind
from ddz_core.state import Phase
from ddz_core.cards import cards_to_counts
from ddz_env.environment import DDZEnv
from ddz_env.baselines import reasonable_action_index
from ddz_belief.constraints import context
from ddz_belief.features import encode,DIM,BASE_DIM
from ddz_belief.distribution import Belief
from ddz_quality.counterfactual import sample_world

def start(seed=31):
    env=DDZEnv(seed)
    while env.current_observation().phase!=Phase.PLAY:
        o=env.current_observation()
        k=ActionKind.CALL if o.phase==Phase.CALL else ActionKind.DECLINE_ROB
        env.step(next(i for i,a in enumerate(o.legal_actions) if a.kind==k))
    return env

def test_prior_conservation_and_truth_independence():
    env=start()
    for _ in range(15):
        if env.done:
            break
        obs=env.current_observation()
        c=context(obs)
        b=Belief(c)
        p=b.marginals()
        assert np.allclose(p.sum(2),1)
        exp=p@np.arange(5)
        assert np.allclose(exp.sum(0),c.pool)
        assert np.allclose(exp.sum(1),[obs.remaining_counts[s] for s in c.seats])
        assert np.allclose(exp[0],np.array(c.fixed_left)+np.array(c.free)*c.target/max(1,sum(c.free)))
        truth=cards_to_counts(env.engine.state.hands[c.seats[0]])
        assert b.nll(truth)>=-1e-10
        h=b.sample_hands(random.Random(1))
        assert set(h[c.seats[0]]).isdisjoint(h[c.seats[1]])
        assert set(c.left_ids)<=set(h[c.seats[0]]) and set(c.right_ids)<=set(h[c.seats[1]])
        for s in c.seats:
            assert len(h[s])==obs.remaining_counts[s]
        other=sample_world(env.engine,random.Random(22))
        assert encode(other.observe(obs.seat))==encode(obs)
        assert context(other.observe(obs.seat))==c
        assert len(encode(obs))==DIM
        assert not any(encode(obs,history=False)[BASE_DIM:])
        env.step(reasonable_action_index(obs,random.Random(3)))

def test_history_required_and_tilt():
    env=start()
    obs=env.current_observation()
    with pytest.raises(ValueError):
        context(env.current_observation(event_limit=0))
    c=context(obs)
    a=Belief(c).marginals()[0]@np.arange(5)
    l=[0.]*15
    r=next(i for i,n in enumerate(c.free) if n)
    l[r]=3
    b=Belief(c,l).marginals()[0]@np.arange(5)
    assert b[r]>a[r]

def test_joint_against_tiny_enumeration():
    from ddz_belief.constraints import Context
    from itertools import product
    from math import comb,exp
    c=Context((1,2),(2,1)+(0,)*13,(0,)*15,(0,)*15,(2,1)+(0,)*13,1,(),(),())
    logits=(.7,-.4)+(0.,)*13
    b=Belief(c,logits)
    w=[(x,comb(2,x)*exp(.7*x-.4*(1-x))) for x in (0,1)]
    p=w[1][1]/sum(v for _,v in w)
    assert b.marginals()[0,0,1]==pytest.approx(p)


def test_sampler_bridge_and_empirical_marginals():
    from ddz_belief.sampler import prepare_sampler
    from ddz_quality.counterfactual import compare
    e=start().engine
    obs=e.observe(e.state.current_seat)
    c=context(obs)
    logits=[0.]*15
    r=next(i for i,n in enumerate(c.free) if n)
    logits[r]=1.2
    b=Belief(c,logits)
    rng=random.Random(102)
    samples=[b.sample_counts(rng)[r] for _ in range(2000)]
    assert np.mean(samples)==pytest.approx(float(b.marginals()[0,r]@np.arange(5)),abs=.09)
    predictor=lambda o: Belief(context(o),logits)
    sample=prepare_sampler(e,predictor)
    assert sample(random.Random(2)).observe(obs.seat)==obs
    other=sample_world(e,random.Random(22))
    assert prepare_sampler(other,predictor)(random.Random(7)).state.hands==sample(random.Random(7)).state.hands
    result=compare(e,obs.legal_actions[0],obs.legal_actions[1],samples=2,belief_predictor=predictor)
    assert result["completed"]==2
    assert result["sampler"]=="supplied_belief_posterior_v1"
