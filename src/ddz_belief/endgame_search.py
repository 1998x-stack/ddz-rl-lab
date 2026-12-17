"""Information-set root search with observation-only continuation policies.

This is sampled rollout evaluation, NOT perfect-information minimax or ISMCTS.
All legal root actions are compared on the same hypothetical worlds and
continuation seeds. No true-world outcome or true hidden cards are consulted.
"""
from dataclasses import dataclass
from time import perf_counter
import random
from ddz_core.actions import ActionKind
from ddz_core.state import Phase,Team
from ddz_core.rules import RuleConfig
from ddz_belief.adaptive import BeliefBudget,select
from ddz_belief.sampler import prepare_sampler
from ddz_quality.counterfactual import rollout

@dataclass(frozen=True)
class SearchBudget:
    belief:BeliefBudget=BeliefBudget()
    own_limit:int=10
    max_candidates:int=8
    samples:int=12
    max_steps:int=80
    min_gain:float=.125
    def __post_init__(self):
        if not 1<=self.own_limit<=20 or self.max_candidates<2 or self.samples<2 or self.max_steps<1 or not 0<=self.min_gain<=1:
            raise ValueError("invalid search budget")

def eligibility(obs,budget):
    if obs.phase!=Phase.PLAY:
        return "auction"
    if len(obs.legal_actions)<=1:
        return "single_action"
    if any(a.kind==ActionKind.PLAY and a.counts==obs.own_counts for a in obs.legal_actions):
        return "immediate_finish"
    if sum(obs.own_counts)>budget.own_limit or sum(obs.remaining_counts)-sum(obs.own_counts)>budget.belief.hidden_limit:
        return "outside_endgame"
    if len(obs.legal_actions)>budget.max_candidates:
        return "candidate_budget"
    return "eligible"

def decide(engine,base_index,*,weights=None,mode="adaptive",seed=0,budget=SearchBudget(),continuation=None):
    started=perf_counter()
    if mode not in ("uniform","behavior","adaptive"):
        raise ValueError("unknown search mode")
    obs=engine.observe(engine.state.current_seat)
    if type(base_index) is not int or not 0<=base_index<len(obs.legal_actions):
        raise ValueError("invalid baseline action")
    gate=eligibility(obs,budget)
    meta={"status":gate,"base_index":base_index,"selected_index":base_index,
          "rollouts":0,"samples":0,"scores":None,"gain":None,"belief":None}
    def result(idx):
        meta.update(selected_index=idx,elapsed_s=perf_counter()-started)
        return idx,meta
    if gate!="eligible":
        return result(base_index)
    if engine.rules!=RuleConfig():
        meta["status"]="unsupported_rules"
        return result(base_index)
    posterior,info=select(obs,weights,random.Random(seed^0xB311),mode,budget.belief)
    meta["belief"]=info
    sampler=prepare_sampler(engine,lambda _:posterior)
    world_rng=random.Random(seed^0xA110C)
    continuation_rng=random.Random(seed^0xC071)
    team=Team.LANDLORD if obs.seat==obs.landlord else Team.FARMERS
    totals=[0]*len(obs.legal_actions)
    for _ in range(budget.samples):
        world=sampler(world_rng)
        common=continuation_rng.getrandbits(48)
        for i,a in enumerate(obs.legal_actions):
            value=rollout(world,a,team,common,continuation,budget.max_steps)
            meta["rollouts"]+=1
            if value is None:
                meta["status"]="censored"
                return result(base_index)
            totals[i]+=value
        meta["samples"]+=1
    scores=[x/budget.samples for x in totals]
    best=max(range(len(scores)),key=lambda i:(scores[i],i==base_index,-i))
    gain=scores[best]-scores[base_index]
    meta.update(status="searched",scores=scores,gain=gain)
    # This is a fixed decision threshold, NOT a statistical confidence bound.
    return result(best if best!=base_index and gain>0 and gain>=budget.min_gain else base_index)
