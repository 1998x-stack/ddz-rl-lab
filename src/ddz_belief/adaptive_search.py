"""Finite-look paired confidence search with a verified proof-first gate.

Intervals cover rollout means under the chosen fixed posterior and policy,
not true win rates. No guarantee at the final empirical fallback.
"""
from dataclasses import dataclass
from math import log,sqrt
from time import perf_counter
import random
from ddz_core.state import Phase,Team
from ddz_core.rules import RuleConfig
from ddz_belief.endgame_search import SearchBudget,eligibility
from ddz_belief.sampler import prepare_sampler
from ddz_belief.search_scaling import choose
from ddz_quality.counterfactual import rollout
from ddz_hand.proof import from_observation

@dataclass(frozen=True)
class AdaptiveBudget:
    looks:tuple=(8,16,32,64)
    alpha:float=.05
    min_gain:float=.125
    proof_states:int=512
    proof_own_limit:int=12
    proof_hidden_limit:int=14
    empirical_at_cap:bool=True
    def __post_init__(self):
        if not self.looks or tuple(sorted(set(self.looks)))!=self.looks or self.looks[0]<2 or not 0<self.alpha<1 or not 0<=self.min_gain<=1 or self.proof_states<1 or not 1<=self.proof_own_limit<=20 or not 2<=self.proof_hidden_limit<=34:
            raise ValueError("invalid adaptive budget")

def bounds_decision(sums,n,base,config):
    """Union-bound Hoeffding across ordered action pairs and fixed looks."""
    k=len(sums)
    radius=sqrt(2*log(2*k*(k-1)*len(config.looks)/config.alpha)/n)
    means=[s/n for s in sums]
    best=max(range(k),key=lambda i:(means[i],i==base,-i))
    others=[i for i in range(k) if i!=base]
    if all(means[i]-means[base]+radius<config.min_gain for i in others):
        return base,"confident_keep",radius
    if best!=base and means[best]-means[base]-radius>=config.min_gain and all(means[best]-means[i]-radius>0 for i in range(k) if i!=best):
        return best,"confident_change",radius
    return None,"undecided",radius

def decide(engine,base,*,seed=0,config=AdaptiveBudget(),budget=SearchBudget(),continuation=None,proof=True,adaptive=True):
    start=perf_counter()
    obs=engine.observe(engine.state.current_seat)
    if not 0<=base<len(obs.legal_actions):
        raise ValueError("invalid baseline")
    m={"status":"unknown","base_index":base,"selected_index":base,"rollouts":0,"samples":0,
       "scores":None,"proof_status":"skipped","proof_states":0,"witness":None,"radius":None,"belief":None}
    def done(i,status):
        m.update(status=status,selected_index=i,elapsed_s=perf_counter()-start)
        return i,m
    if engine.rules!=RuleConfig():
        return done(base,"unsupported_rules")
    if proof and obs.phase==Phase.PLAY and sum(obs.own_counts)<=config.proof_own_limit and sum(obs.remaining_counts)-sum(obs.own_counts)<=config.proof_hidden_limit:
        p=from_observation(obs,obs.legal_actions[base],config.proof_states)
        m.update(proof_status=p.status,proof_states=p.states)
        if p.status=="certified":
            m["witness"]=[a.to_dict() for a in p.sequence]
            return done(obs.legal_actions.index(p.sequence[0]),"certified")
    if not adaptive:
        return done(base,"proof_only")
    gate=eligibility(obs,budget)
    if gate!="eligible":
        return done(base,gate)
    sample=prepare_sampler(engine)
    wr=random.Random(seed^0xA110C)
    cr=random.Random(seed^0xC071)
    team=Team.LANDLORD if obs.seat==obs.landlord else Team.FARMERS
    sums=[0]*len(obs.legal_actions)
    for n in range(1,config.looks[-1]+1):
        world=sample(wr)
        common=cr.getrandbits(48)
        for i,a in enumerate(obs.legal_actions):
            v=rollout(world,a,team,common,continuation,budget.max_steps)
            m["rollouts"]+=1
            if v is None:
                m["scores"]=None
                return done(base,"censored")
            sums[i]+=v
        m["samples"]=n
        if n in config.looks:
            m["scores"]=[s/n for s in sums]
            i,status,radius=bounds_decision(sums,n,base,config)
            m["radius"]=radius
            if i is not None:
                return done(i,status)
    if not config.empirical_at_cap:
        return done(base,"cap_abstain")
    return done(choose(m["scores"],base,config.min_gain),"cap_empirical")
