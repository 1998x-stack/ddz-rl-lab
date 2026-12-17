"""Nested, matched root-rollout budgets and independent reference scoring."""
import random
from time import perf_counter
from ddz_core.state import Team
from ddz_core.rules import RuleConfig
from ddz_belief.endgame_search import SearchBudget,eligibility
from ddz_belief.sampler import prepare_sampler
from ddz_quality.counterfactual import rollout

def choose(scores,base,min_gain=.125):
    best=max(range(len(scores)),key=lambda i:(scores[i],i==base,-i))
    return best if scores[best]>scores[base] and scores[best]-scores[base]>=min_gain else base

def curve(engine,base,budgets,*,seed,continuation=None,budget=SearchBudget()):
    """All budgets are prefixes of the same draws; timing is cumulative."""
    budgets=tuple(budgets)
    if not budgets or sorted(set(budgets))!=list(budgets) or budgets[0]<2:
        raise ValueError("strictly increasing budgets >=2 required")
    obs=engine.observe(engine.state.current_seat)
    if engine.rules!=RuleConfig() or eligibility(obs,budget)!="eligible":
        raise ValueError("eligible default-rule play fixture required")
    if not 0<=base<len(obs.legal_actions):
        raise ValueError("invalid baseline")
    start=perf_counter()
    sampler=prepare_sampler(engine)
    wr=random.Random(seed^0xA110C)
    cr=random.Random(seed^0xC071)
    team=Team.LANDLORD if obs.seat==obs.landlord else Team.FARMERS
    totals=[0]*len(obs.legal_actions)
    out={}
    for n in range(1,budgets[-1]+1):
        w=sampler(wr)
        common=cr.getrandbits(48)
        for i,a in enumerate(obs.legal_actions):
            v=rollout(w,a,team,common,continuation,budget.max_steps)
            if v is None:
                raise RuntimeError("censored rollout; reject entire benchmark run")
            totals[i]+=v
        if n in budgets:
            scores=[v/n for v in totals]
            out[n]={"scores":scores,"chosen":choose(scores,base,budget.min_gain),
                    "rollouts":n*len(scores),"elapsed_ms":1000*(perf_counter()-start)}
    return out
