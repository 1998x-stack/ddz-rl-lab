"""Exact small-support Bayes and budgeted self-normalized importance sampling.

The previous uniform constrained prior is the proposal. Behavior evidence is
rank-based; deterministic physical-card identity selection is not modeled.
"""
from dataclasses import dataclass
from math import exp,log
import numpy as np
from .distribution import Belief

def enumerate_counts(c,limit):
    """Return all feasible rank allocations or None after limit+1."""
    if limit<1:
        raise ValueError("positive limit")
    result=[]
    suffix=[0]*16
    for i in range(14,-1,-1):
        suffix[i]=suffix[i+1]+c.free[i]
    def visit(i,remaining,x):
        if len(result)>limit:
            return
        if i==15:
            if remaining==0:
                result.append(tuple(k+b for k,b in zip(x,c.fixed_left)))
            return
        for k in range(max(0,remaining-suffix[i+1]),min(c.free[i],remaining)+1):
            visit(i+1,remaining-k,x+[k])
            if len(result)>limit:
                break
    visit(0,c.target,[])
    return None if len(result)>limit else result

@dataclass
class Posterior:
    prior: Belief
    counts: tuple
    weights: np.ndarray
    mode: str
    ess: float|None
    particles: int
    shrinkage: float
    fallback: bool
    def marginals(self):
        p=np.zeros((2,15,5))
        for x,w in zip(self.counts,self.weights):
            for i,n in enumerate(x):
                p[0,i,n]+=w
                p[1,i,self.prior.context.pool[i]-n]+=w
        return (1-self.shrinkage)*p+self.shrinkage*self.prior.marginals()
    def sample_counts(self,rng):
        if rng.random()<self.shrinkage:
            return self.prior.sample_counts(rng)
        return self.counts[rng.choices(range(len(self.counts)),weights=self.weights,k=1)[0]]
    def nll(self,label):
        if self.mode!="exact":
            return None  # never treat missing particles as a zero-probability event
        p=sum(w for x,w in zip(self.counts,self.weights) if x==tuple(label))
        prior=exp(-self.prior.nll(label))
        return -log((1-self.shrinkage)*p+self.shrinkage*prior)

def infer(history,weights,rng,*,particles=96,exact_limit=128,shrinkage=.1,min_ess=8):
    if particles<2 or exact_limit<1 or not 0<=shrinkage<=1 or min_ess<1:
        raise ValueError("invalid inference budget")
    prior=Belief(history.c)
    candidates=enumerate_counts(history.c,exact_limit)
    exact=candidates is not None
    if not exact:
        candidates=[prior.sample_counts(rng) for _ in range(particles)]
    cache={}
    logs=[]
    for x in candidates:
        if x not in cache:
            cache[x]=history.log_likelihood(x,weights)
        logs.append(cache[x]-prior.nll(x) if exact else cache[x])
    z=np.array(logs)
    p=np.exp(z-z.max())
    p/=p.sum()
    ess=None if exact else float(1/np.sum(p*p))
    fallback=not exact and ess<min_ess
    return Posterior(prior,tuple(candidates),p,"exact" if exact else "importance",
                     ess,len(candidates),1. if fallback else shrinkage,fallback)
