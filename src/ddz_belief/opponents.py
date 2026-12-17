"""Latent fixed-per-seat policy population; rank-level public-history likelihood."""
from dataclasses import dataclass
import numpy as np
from .likelihood import DIM,design
from .behavior_posterior import infer

def logsumexp(x,axis=None):
    a=np.asarray(x,dtype=float)
    m=np.max(a,axis=axis,keepdims=True)
    return np.squeeze(m+np.log(np.exp(a-m).sum(axis=axis,keepdims=True)),axis=axis)

@dataclass
class Population:
    names: tuple
    weights: np.ndarray
    prior: np.ndarray|None=None

    def __post_init__(self):
        self.weights=np.asarray(self.weights,dtype=float)
        if not self.names or len(set(self.names))!=len(self.names) or self.weights.shape!=(len(self.names),DIM) or not np.isfinite(self.weights).all():
            raise ValueError("invalid population weights")
        self.prior=np.asarray(self.prior if self.prior is not None else np.ones(len(self.names)),dtype=float)
        if self.prior.shape!=(len(self.names),) or not np.isfinite(self.prior).all() or np.any(self.prior<=0):
            raise ValueError("positive prior required")
        self.prior=self.prior/self.prior.sum()

    def seat_log_evidence(self,history,left):
        # Same latent policy for all actions of a seat, not independently redrawn per action.
        logp={s:np.log(self.prior).copy() for s in history.c.seats}
        for d,a in history.decisions(left):
            z=design(d)@self.weights.T
            logp[d.seat]+=z[d.actions.index(a)]-logsumexp(z,axis=0)
        return logp

    def log_likelihood(self,history,left):
        return sum(float(logsumexp(v)) for v in self.seat_log_evidence(history,left).values())

    def style_marginals(self,history,posterior):
        """Model-family responsibilities, conditional on behavior component only.
        Uniform shrinkage has no style evidence; return it as prior responsibility.
        """
        result={s:np.zeros(len(self.names)) for s in history.c.seats}
        if posterior.shrinkage<1:
            for x,w in zip(posterior.counts,posterior.weights):
                for s,v in self.seat_log_evidence(history,x).items():
                    result[s]+=w*np.exp(v-logsumexp(v))
        return {s:(1-posterior.shrinkage)*v+posterior.shrinkage*self.prior for s,v in result.items()}

class PopulationHistory:
    def __init__(self,history,population):
        self.history=history
        self.c=history.c
        self.population=population
    def log_likelihood(self,left,unused):
        return self.population.log_likelihood(self.history,left)

def infer_population(history,population,rng,**kwargs):
    return infer(PopulationHistory(history,population),None,rng,**kwargs)
