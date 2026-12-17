"""Rank-level action likelihood and hypothetical public-history reconstruction.

A policy sees only the acting player's hypothetical hand and past public state.
No simulator truth, actual seed, or future action is used as a policy feature.
"""
from dataclasses import dataclass
import numpy as np
from ddz_core.actions import Action,ActionKind
from ddz_core.rules import generate_plays,pattern_from_action,RuleConfig
from ddz_core.state import Phase
from .constraints import context,current_events

FEATURES=("call","rob","bid_strength","rob_strength","pass","cards","split",
          "singles_left","rank","bomb","teammate_pass","urgent_pass","finish",
          "high_spend","lead_play")
DIM=len(FEATURES)
TEACHER=np.array([-2.,-2.8,3.,3.,-.3,2.5,-2.,-1.1,-.6,-2.,2.8,-2.5,5.,-.8,.2])
SHIFT=np.array([-.6,-1.,1.5,1.5,.7,1.5,-1.,-.5,.3,-.5,.7,-1.,4.,.4,.2])

@dataclass(frozen=True)
class Decision:
    hand: tuple
    phase: Phase
    seat: int
    landlord: int|None
    sizes: tuple
    last_seat: int|None
    last: object
    actions: tuple

def from_observation(o):
    return Decision(o.own_counts,o.phase,o.seat,o.landlord,o.remaining_counts,
                    o.last_play_seat,o.last_play,o.legal_actions)

def design(d):
    h=d.hand
    out=np.zeros((len(d.actions),DIM),dtype=np.float64)
    for i,a in enumerate(d.actions):
        if d.phase!=Phase.PLAY:
            strength=(sum(h[12:])+2*sum(n==4 for n in h[:13])+int(bool(h[13] and h[14])))/4
            if a.kind==ActionKind.CALL:
                out[i,0:3:2]=[1,strength]
            elif a.kind==ActionKind.ROB:
                out[i,1:4:2]=[1,strength]
            continue
        teammate=d.seat!=d.landlord and d.last_seat is not None and d.last_seat!=d.landlord
        enemies=[d.sizes[s] for s in range(3) if s!=d.seat and (d.seat==d.landlord or s==d.landlord)]
        urgent=min(enemies)<=2
        if a.kind==ActionKind.PASS:
            out[i,[4,10,11]]=[1,float(teammate),float(urgent)]
            continue
        after=tuple(n-k for n,k in zip(h,a.counts))
        kind,rank,_=a.pattern_key
        out[i,[5,6,7,8,9,12,13,14]]=[
            sum(a.counts)/5,
            sum(n>=2 and k>0 and r==1 for n,k,r in zip(h,a.counts,after))/3,
            sum(r==1 for r in after)/5,rank/14,
            float(kind in ("BOMB","ROCKET")),float(not any(after)),
            sum(a.counts[12:])/3,float(d.last is None)]
    return out

def probabilities(d,weights):
    z=design(d)@np.asarray(weights,dtype=float)
    z-=z.max()
    p=np.exp(z)
    return p/p.sum()

def action_event(e):
    if e.kind=="PLAYED":
        return Action(ActionKind.PLAY,tuple(e.public["counts"]),tuple(e.public["pattern"]))
    kinds={"CALLED":ActionKind.CALL,"DECLINE_CALL":ActionKind.DECLINE_CALL,
           "ROBBED":ActionKind.ROB,"DECLINE_ROB":ActionKind.DECLINE_ROB,"PASS":ActionKind.PASS}
    return Action.simple(kinds[e.kind]) if e.kind in kinds else None

class History:
    """Compile once per target observation; reconstruct rank hands per allocation."""
    def __init__(self,obs,rules=None):
        self.obs=obs
        self.c=context(obs)
        self.rules=rules or RuleConfig()
        self.events=current_events(obs)
        self.bottom=obs.public_bottom_counts
        self.steps=[]
        last=last_seat=landlord=None
        phase=Phase.CALL
        sizes=[17,17,17]
        for e in self.events:
            if e.kind=="LANDLORD_GRANTED":
                landlord=e.actor
                sizes[landlord]+=3
                phase=Phase.PLAY
                self.steps.append(("grant",landlord,None,None,None,None,None))
                continue
            if e.kind=="TRICK_RESET":
                last=last_seat=None
                continue
            a=action_event(e)
            if a is None:
                continue
            self.steps.append(("action",e.actor,a,phase,landlord,tuple(sizes),(last,last_seat)))
            if e.kind=="CALLED":
                phase=Phase.ROB
            if a.kind==ActionKind.PLAY:
                sizes[e.actor]-=sum(a.counts)
                last=pattern_from_action(a)
                last_seat=e.actor
        if tuple(sizes)!=obs.remaining_counts or landlord!=obs.landlord:
            raise ValueError("public history inconsistent with target")
    
    def decisions(self,left):
        o,c=self.obs,self.c
        # Reverse all public played ranks, then remove landlord bottom pre-auction.
        right=tuple(n-k for n,k in zip(c.pool,left))
        hands=[None]*3
        hands[o.seat]=o.own_counts
        hands[c.seats[0]]=tuple(left)
        hands[c.seats[1]]=right
        for s in range(3):
            hands[s]=tuple(n+p-(self.bottom[i] if s==o.landlord else 0)
                           for i,(n,p) in enumerate(zip(hands[s],o.played_counts_by_seat[s])))
            if sum(hands[s])!=17 or any(n<0 for n in hands[s]):
                raise ValueError("infeasible initial hand")
        for kind,s,a,phase,landlord,sizes,trick in self.steps:
            if kind=="grant":
                hands[s]=tuple(n+b for n,b in zip(hands[s],self.bottom))
                continue
            last,last_seat=trick
            h=hands[s]
            if phase==Phase.CALL:
                actions=(Action.simple(ActionKind.CALL),Action.simple(ActionKind.DECLINE_CALL))
            elif phase==Phase.ROB:
                actions=(Action.simple(ActionKind.ROB),Action.simple(ActionKind.DECLINE_ROB))
            else:
                actions=generate_plays(h,last,self.rules)
                if last is not None:
                    actions+=(Action.simple(ActionKind.PASS),)
            if a not in actions:
                raise ValueError("rank reconstruction produced illegal public action")
            if s!=o.seat:
                yield Decision(h,phase,s,landlord,sizes,last_seat,last,actions),a
            if a.kind==ActionKind.PLAY:
                hands[s]=tuple(n-k for n,k in zip(h,a.counts))
        if hands[o.seat]!=o.own_counts or hands[c.seats[0]]!=tuple(left) or hands[c.seats[1]]!=right:
            raise AssertionError("reconstruction mismatch")

    def log_likelihood(self,left,weights):
        total=0.
        for d,a in self.decisions(left):
            p=probabilities(d,weights)
            total+=float(np.log(p[d.actions.index(a)]))
        return total

def fit(examples,epochs=8,lr=.015,seed=1):
    """Conditional maximum likelihood of public actions, linear softmax policy."""
    if not examples or epochs<1:
        raise ValueError("nonempty training data required")
    rng=np.random.default_rng(seed)
    w=np.zeros(DIM)
    m=np.zeros(DIM)
    v=np.zeros(DIM)
    step=0
    losses=[]
    for _ in range(epochs):
        total=0.
        for batch in np.array_split(rng.permutation(len(examples)),max(1,(len(examples)+63)//64)):
            grad=np.zeros(DIM)
            for i in batch:
                x,y=examples[i]
                z=x@w
                z-=z.max()
                p=np.exp(z)
                p/=p.sum()
                total-=np.log(p[y])
                grad+=p@x-x[y]
            grad=grad/len(batch)+.001*w
            step+=1
            m=.9*m+.1*grad
            v=.999*v+.001*grad**2
            w-=lr*(m/(1-.9**step))/(np.sqrt(v/(1-.999**step))+1e-8)
        losses.append(float(total/len(examples)))
    return w,losses
