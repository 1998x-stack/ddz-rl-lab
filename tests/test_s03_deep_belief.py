import random
import numpy as np
import pytest
from ddz_core.cards import cards_to_counts
from ddz_core.state import Phase
from ddz_env.environment import DDZEnv
from ddz_belief.likelihood import History,TEACHER,from_observation,probabilities,design,fit
from ddz_belief.behavior_posterior import infer,enumerate_counts
from ddz_belief.distribution import Belief
from ddz_quality.counterfactual import sample_world

def test_reconstructed_actual_action_likelihood():
    env=DDZEnv(33126)
    rng=random.Random(3)
    recorded=[]
    deal=0
    for _ in range(180):
        if env.done:
            break
        obs=env.current_observation()
        if obs.deal_index!=deal:
            recorded=[]
            deal=obs.deal_index
        d=from_observation(obs)
        p=probabilities(d,TEACHER)
        if obs.phase==Phase.PLAY and len(recorded)>6:
            h=History(obs)
            label=cards_to_counts(env.engine.state.hands[h.c.seats[0]])
            expected=sum(logp for s,logp in recorded if s!=obs.seat)
            assert h.log_likelihood(label,TEACHER)==pytest.approx(expected)
            # No dependence on actual hidden hands beyond explicit sampled label.
            w=sample_world(env.engine,random.Random(7))
            other=History(w.observe(obs.seat))
            assert other.log_likelihood(label,TEACHER)==pytest.approx(expected)
            return
        idx=rng.choices(range(len(p)),weights=p,k=1)[0]
        recorded.append((obs.seat,float(np.log(p[idx]))))
        env.step(idx)
    pytest.fail("missing play fixture")

def test_exact_and_particle_posterior():
    from ddz_belief.constraints import Context
    from types import SimpleNamespace
    c=Context((1,2),(2,1)+(0,)*13,(0,)*15,(0,)*15,(2,1)+(0,)*13,1,(),(),())
    h=SimpleNamespace(c=c,log_likelihood=lambda x,w: float(np.log(3) if x[0] else 0))
    post=infer(h,TEACHER,random.Random(1),shrinkage=0.)
    assert post.mode=="exact" and post.marginals()[0,0,1]==pytest.approx(6/7)
    assert post.nll((1,0)+(0,)*13)==pytest.approx(-np.log(6/7))
    assert enumerate_counts(c,1) is None
    mc=infer(h,TEACHER,random.Random(1),particles=2000,exact_limit=1,shrinkage=0.)
    assert mc.mode=="importance" and mc.nll((1,0)+(0,)*13) is None
    assert mc.marginals()[0,0,1]==pytest.approx(6/7,abs=.03)
    assert np.allclose(mc.marginals().sum(2),1)
    fallback=infer(h,TEACHER,random.Random(1),particles=2,exact_limit=1)
    assert fallback.fallback and np.allclose(fallback.marginals(),Belief(c).marginals())

def test_fit():
    examples=[]
    x=np.zeros((2,len(TEACHER)))
    x[0,0]=1
    examples=[(x,0)]*128
    w,loss=fit(examples,epochs=8)
    assert loss[-1]<loss[0] and w[0]>0


def test_behavior_sampler_bridge():
    from ddz_belief.sampler import prepare_sampler
    from ddz_core.actions import ActionKind
    env=DDZEnv(22)
    while env.current_observation().phase!=Phase.PLAY:
        o=env.current_observation()
        kind=ActionKind.CALL if o.phase==Phase.CALL else ActionKind.DECLINE_ROB
        env.step(next(i for i,a in enumerate(o.legal_actions) if a.kind==kind))
    obs=env.current_observation()
    def predict(o):
        return infer(History(o),TEACHER,random.Random(8),particles=16)
    sample=prepare_sampler(env.engine,predict)
    other=sample_world(env.engine,random.Random(5))
    w=sample(random.Random(9))
    assert w.observe(obs.seat)==obs
    assert w.state.hands==prepare_sampler(other,predict)(random.Random(9)).state.hands
    w.assert_invariants()
