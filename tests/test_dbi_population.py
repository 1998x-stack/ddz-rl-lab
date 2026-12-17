import random
from types import SimpleNamespace
import numpy as np
import pytest
from ddz_core.actions import Action,ActionKind
from ddz_core.state import Phase
from ddz_belief.likelihood import Decision,DIM
from ddz_belief.opponents import Population,infer_population
from ddz_belief.constraints import Context
from ddz_belief.distribution import Belief

def test_latent_fixed_seat_not_per_action():
    a=Action.simple(ActionKind.CALL)
    b=Action.simple(ActionKind.DECLINE_CALL)
    d=Decision((0,)*15,Phase.CALL,1,None,(17,17,17),None,None,(a,b))
    w=np.zeros((2,DIM))
    w[:,0]=[np.log(9),-np.log(9)]
    pop=Population(("a","b"),w)
    h=SimpleNamespace(c=SimpleNamespace(seats=(1,2)),decisions=lambda x: iter([(d,a),(d,a)]))
    # Mixture of products: .5*.9^2+.5*.1^2, not (.5*.9+.5*.1)^2.
    assert np.exp(pop.log_likelihood(h,None))==pytest.approx(.41)
    evidence=pop.seat_log_evidence(h,None)
    assert np.exp(evidence[1]).sum()==pytest.approx(.41)
    assert np.exp(evidence[2]).sum()==pytest.approx(1.)

def test_zero_likelihood_recovers_prior():
    c=Context((1,2),(2,1)+(0,)*13,(0,)*15,(0,)*15,(2,1)+(0,)*13,1,(),(),())
    h=SimpleNamespace(c=c,decisions=lambda x: iter([]))
    pop=Population(("a","b"),np.zeros((2,DIM)))
    p=infer_population(h,pop,random.Random(2))
    assert p.mode=="exact"
    assert np.allclose(p.marginals(),Belief(c).marginals())
    assert np.allclose(pop.style_marginals(h,p)[1],[.5,.5])
    with pytest.raises(ValueError):
        Population(("a","a"),np.zeros((2,DIM)))


def test_style_responsibilities_marginalize_hands():
    a=Action.simple(ActionKind.CALL)
    b=Action.simple(ActionKind.DECLINE_CALL)
    d=Decision((0,)*15,Phase.CALL,1,None,(17,17,17),None,None,(a,b))
    c=Context((1,2),(2,1)+(0,)*13,(0,)*15,(0,)*15,(2,1)+(0,)*13,1,(),(),())
    w=np.zeros((2,DIM))
    w[:,0]=[np.log(9),-np.log(9)]
    pop=Population(("a","b"),w)
    h=SimpleNamespace(c=c,decisions=lambda x: iter([(d,a),(d,a)]))
    p=infer_population(h,pop,random.Random(2),shrinkage=0.)
    assert np.allclose(pop.style_marginals(h,p)[1],[81/82,1/82])
    assert np.allclose(p.marginals(),Belief(c).marginals())


def test_behavior_trace_probability_and_manifest(tmp_path):
    import gzip,json
    from ddz_env.environment import DDZEnv
    from ddz_belief.behavior_data import decision_record,write_dataset,SCHEMA
    obs=DDZEnv(3).current_observation()
    a=decision_record(obs,"v2",0,0,.1)
    b=decision_record(obs,"v2",1,0,.1)
    assert a["behavior_probability"]==pytest.approx(.9+.1/len(obs.legal_actions))
    assert b["behavior_probability"]==pytest.approx(.1/len(obs.legal_actions))
    assert "seed" not in a and "hands" not in a
    path=tmp_path/"data.jsonl.gz"
    write_dataset(path,[{"deal_seed":3,"decisions":[a]}],{"v2":"a"*64},.1)
    with gzip.open(path,"rt") as f:
        rows=[json.loads(l) for l in f]
    assert rows[0]["schema"]==SCHEMA and rows[0]["split"]=="train"
    assert rows[1]["decisions"][0]["chosen_index"]==0
