"""Explicit stage-dependent inference; no hidden state or learned gate."""
from dataclasses import dataclass
import random
import numpy as np
from ddz_core.state import Phase
from ddz_belief.constraints import context,current_events
from ddz_belief.distribution import Belief
from ddz_belief.likelihood import DIM,History
from ddz_belief.behavior_posterior import infer

@dataclass(frozen=True)
class BeliefBudget:
    hidden_limit:int=14
    late_limit:int=10
    particles:int=64
    exact_limit:int=128
    shrinkage:float=.1
    min_ess:float=8.
    condition_on_auction:bool=True
    def __post_init__(self):
        if not 1<=self.late_limit<=self.hidden_limit<=34 or self.particles<2 or self.exact_limit<1 or not 0<=self.shrinkage<=1 or not 1<=self.min_ess<=self.particles:
            raise ValueError("invalid belief budget")

class PlayHistory(History):
    """Exclude auction interventions from likelihood, retain public card constraints."""
    def decisions(self,left):
        yield from ((d,a) for d,a in super().decisions(left) if d.phase==Phase.PLAY)

def select(obs,weights,rng,mode="adaptive",budget=BeliefBudget()):
    if mode not in ("uniform","behavior","adaptive") or obs.phase!=Phase.PLAY:
        raise ValueError("invalid belief mode/phase")
    c=context(obs)
    prior=Belief(c)
    hidden=sum(c.pool)
    meta={"hidden":hidden,"requested":mode,"effective":"uniform","ess":None,
          "posterior_candidates":0,"fallback":False}
    if mode=="uniform" or (mode=="adaptive" and hidden>budget.late_limit):
        return prior,meta
    if hidden>budget.hidden_limit:
        meta["fallback"]=True
        return prior,meta
    if not budget.condition_on_auction and not any(e.kind in ("PLAYED","PASS") and e.actor!=obs.seat for e in current_events(obs)):
        return prior,meta
    w=np.asarray(weights,dtype=float)
    if w.shape!=(DIM,) or not np.isfinite(w).all():
        raise ValueError("finite behavior coefficients required")
    history=History(obs) if budget.condition_on_auction else PlayHistory(obs)
    post=infer(history,w,rng,particles=budget.particles,exact_limit=budget.exact_limit,
               shrinkage=budget.shrinkage,min_ess=budget.min_ess)
    meta.update(effective="uniform" if post.fallback else post.mode,ess=post.ess,
                posterior_candidates=post.particles,fallback=post.fallback)
    return (prior if post.fallback else post),meta
