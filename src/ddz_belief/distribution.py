"""Conditional exponential tilt of uniform physical-card allocations.

For free rank counts f and left free size m, probability of vector x is
proportional to product C(f_r,x_r)*exp(logit_r*x_r), with sum x=m.
DP calculates normalization, exact rank marginals and joint samples.
Zero logits give the exact public-constraints uniform allocation prior.
"""
from math import comb,exp,log,isfinite
import numpy as np
from ddz_core.cards import card_rank
from .constraints import Context

class Belief:
    def __init__(self,c:Context,logits=None):
        self.context=c
        self.logits=tuple(float(x) for x in ([0.]*15 if logits is None else logits))
        if len(self.logits)!=15 or any(not isfinite(x) or abs(x)>4 for x in self.logits):
            raise ValueError("15 finite logits in [-4,4] required")
        self.weights=[np.array([comb(f,k)*exp(l*k) for k in range(f+1)],dtype=np.float64)
                      for f,l in zip(c.free,self.logits)]
        self.prefix=[np.array([1.])]
        for w in self.weights:
            self.prefix.append(np.convolve(self.prefix[-1],w))
        self.suffix=[None]*16
        self.suffix[15]=np.array([1.])
        for i in range(14,-1,-1):
            self.suffix[i]=np.convolve(self.weights[i],self.suffix[i+1])
        self.z=float(self.prefix[15][c.target])
        if not isfinite(self.z) or self.z<=0:
            raise ValueError("impossible allocation")
    
    def marginals(self):
        """(2,15,5) count probabilities, not independent seat assignments."""
        c=self.context
        p=np.zeros((2,15,5),dtype=np.float64)
        for i,w in enumerate(self.weights):
            other=np.convolve(self.prefix[i],self.suffix[i+1])
            for k,v in enumerate(w):
                n=c.target-k
                if 0<=n<len(other):
                    prob=float(v*other[n]/self.z)
                    left=c.fixed_left[i]+k
                    p[0,i,left]=prob
                    p[1,i,c.pool[i]-left]=prob
        return p

    def nll(self,left_counts):
        c=self.context
        if len(left_counts)!=15:
            raise ValueError("15 ranks required")
        x=[n-b for n,b in zip(left_counts,c.fixed_left)]
        if sum(x)!=c.target or any(not 0<=n<=f for n,f in zip(x,c.free)):
            raise ValueError("infeasible label")
        return log(self.z)-sum(log(w[n]) for w,n in zip(self.weights,x))

    def sample_counts(self,rng):
        remain=self.context.target
        chosen=[]
        for i,w in enumerate(self.weights):
            suf=self.suffix[i+1]
            options=[k for k in range(len(w)) if 0<=remain-k<len(suf)]
            k=rng.choices(options,weights=[float(w[k]*suf[remain-k]) for k in options],k=1)[0]
            chosen.append(k)
            remain-=k
        assert remain==0
        return tuple(k+b for k,b in zip(chosen,self.context.fixed_left))

    def sample_hands(self,rng):
        c=self.context
        chosen=self.sample_counts(rng)
        left=list(c.left_ids)
        right=list(c.right_ids)
        for i in range(15):
            ids=[x for x in c.free_ids if card_rank(x)==i]
            rng.shuffle(ids)
            k=chosen[i]-c.fixed_left[i]
            left.extend(ids[:k])
            right.extend(ids[k:])
        return {c.seats[0]:sorted(left),c.seats[1]:sorted(right)}
