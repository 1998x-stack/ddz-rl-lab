import random
from dataclasses import replace
from types import SimpleNamespace
import pytest
from ddz_core.cards import counts_from_ranks as c
from ddz_core.rules import generate_plays,pattern_from_action
from ddz_hand.proof import solve,verify
from ddz_hand.tactical_cases import evaluate_cases
from ddz_belief.adaptive_search import AdaptiveBudget,bounds_decision,decide
from ddz_belief.endgame_benchmark import collect,restore
from ddz_env.baselines import reasonable_action_index
from ddz_quality.counterfactual import sample_world

def test_constructed_cases():
    rows=evaluate_cases()
    assert all(r["passed"] for r in rows),[r for r in rows if not r["passed"]]

def test_proof_rejects_invalid_sequence():
    h,p=c("BJ","3"),c("A","2")
    legal=generate_plays(h)
    result=solve(h,p,1,legal)
    assert result.status=="certified"
    assert verify(h,p,1,legal,result.sequence)
    assert not verify(h,p,1,legal,result.sequence[::-1])
    assert not verify(h,p,1,legal,result.sequence[:-1])

def test_confidence_and_cap():
    b=AdaptiveBudget(looks=(8,16,32,64))
    assert bounds_decision([4,8],8,0,b)[0] is None
    assert bounds_decision([0,64],64,0,b)[:2]==(1,"confident_change")
    assert bounds_decision([64,0],64,0,b)[:2]==(0,"confident_keep")

class Reasonable:
    def act(self,o,rng,epsilon=0.):
        return SimpleNamespace(local_index=reasonable_action_index(o,rng))

def test_no_hidden_state_and_prefix_equivalence():
    from ddz_belief.search_scaling import curve
    fs=collect(Reasonable(),Reasonable(),200,12)
    assert fs
    f=fs[0]
    e=restore(f)
    b=AdaptiveBudget(looks=(2,4))
    a,r=decide(e,f.base,seed=12,config=b,proof=False)
    other=sample_world(e,random.Random(7))
    aa,rr=decide(other,f.base,seed=12,config=b,proof=False)
    for x in (r,rr):
        x.pop("elapsed_s")
    assert (a,r)==(aa,rr)
    fixed=curve(e,f.base,[4],seed=12)[4]
    assert r["scores"]==fixed["scores"] and a==fixed["chosen"]
    assert e.state_digest()==f.digest

def test_random_certificates_against_actual_pooled_replies():
    from ddz_core.cards import cards_to_counts
    rng=random.Random(712)
    for _ in range(120):
        cards=rng.sample(range(54),12)
        h,p=cards_to_counts(cards[:6]),cards_to_counts(cards[6:])
        legal=generate_plays(h)
        r=solve(h,p,3,legal,max_states=64)
        if r.sequence:
            assert verify(h,p,3,legal,r.sequence)
            for a in r.sequence[:-1]:
                assert not any(sum(b.counts)<=3 for b in generate_plays(p,pattern_from_action(a)))


def test_proof_execution_on_replayed_public_states():
    from ddz_core.actions import ActionKind
    from ddz_core.state import Phase
    from ddz_hand.proof import from_observation
    p=Reasonable()
    cases=collect(p,p,400,80,first_only=False)
    tested=0
    for f in cases:
        e=restore(f)
        o=e.observe(e.state.current_seat)
        proof=from_observation(o)
        if proof.status!="certified":
            continue
        for k in range(5):
            w=sample_world(e,random.Random(700+k))
            for j,a in enumerate(proof.sequence):
                assert w.state.current_seat==o.seat and a in w.legal_actions()
                w.step(a)
                if j<len(proof.sequence)-1:
                    for _ in range(2):
                        legal=w.legal_actions()
                        assert len(legal)==1 and legal[0].kind==ActionKind.PASS
                        w.step(legal[0])
            assert w.state.phase==Phase.FINISHED
            assert w.state.winner is not None and not w.state.hands[o.seat]
        tested+=1
        if tested==5:
            break
    assert tested>=1
