"""Bounded constructive finish proof using only public rank inventory.

Every nonterminal play must be unbeatable even in the pooled unseen hand
with the maximum other-seat capacity. This is sufficient, not necessary.
Unknown never means loss. Default rules only.
"""
from dataclasses import dataclass
from functools import lru_cache
from ddz_core.actions import ActionKind
from ddz_core.cards import check_counts,FULL_COUNTS
from ddz_core.rules import generate_plays,pattern_from_action,RuleConfig
from ddz_hand.control import guaranteed_control,unseen_context

@dataclass(frozen=True)
class Proof:
    status:str
    sequence:tuple
    states:int

def validate_inventory(hand,pool,capacity):
    h,p=check_counts(hand),check_counts(pool)
    if not any(h) or not 1<=capacity<=20 or not capacity<=sum(p)<=2*capacity or any(a+b>n for a,b,n in zip(h,p,FULL_COUNTS)):
        raise ValueError("invalid public inventory")
    return h,p

@lru_cache(maxsize=16384)
def unbeatable(a,pool,capacity):
    if a.kind!=ActionKind.PLAY:
        return False
    if guaranteed_control(a,pool,capacity):
        return True
    # Stronger exact pooled-response check on bounded small inventories.
    if sum(pool)>14:
        return False
    return not any(sum(b.counts)<=capacity for b in generate_plays(pool,pattern_from_action(a)))

def verify(hand,pool,capacity,legal,sequence):
    """Independent witness check. Never trusts a solver status or hidden truth."""
    h,p=validate_inventory(hand,pool,capacity)
    if not sequence or sequence[0] not in legal:
        return False
    for i,a in enumerate(sequence):
        if a.kind!=ActionKind.PLAY or a not in generate_plays(h):
            return False
        h=tuple(x-y for x,y in zip(h,a.counts))
        if not any(h):
            return i==len(sequence)-1
        if sum(p)<=14:
            if any(sum(b.counts)<=capacity for b in generate_plays(p,pattern_from_action(a))):
                return False
        elif not guaranteed_control(a,p,capacity):
            return False
    return False

def solve(hand,pool,capacity,legal,*,preferred=None,max_states=512):
    h,p=validate_inventory(hand,pool,capacity)
    if max_states<1:
        raise ValueError("positive state budget")
    legal=tuple(legal)
    if any(a.kind==ActionKind.PLAY and a not in generate_plays(h) for a in legal):
        raise ValueError("illegal root play")
    roots=sorted((a for a in legal if a.kind==ActionKind.PLAY),
                 key=lambda a:(a.counts!=h,a!=preferred,-sum(a.counts),a.pattern_key,a.counts))
    memo={}
    states=0
    exhausted=False
    def tail(rest):
        nonlocal states,exhausted
        if not any(rest):
            return ()
        if rest in memo:
            return memo[rest]
        if states>=max_states:
            exhausted=True
            return None
        states+=1
        for a in reversed(generate_plays(rest)):
            if a.counts==rest:
                memo[rest]=(a,)
                return memo[rest]
            if unbeatable(a,p,capacity):
                child=tail(tuple(x-y for x,y in zip(rest,a.counts)))
                if child is not None:
                    memo[rest]=(a,)+child
                    return memo[rest]
        if not exhausted:
            memo[rest]=None
        return None
    for a in roots:
        rest=tuple(x-y for x,y in zip(h,a.counts))
        if not any(rest):
            seq=(a,)
        elif unbeatable(a,p,capacity):
            child=tail(rest)
            if child is None:
                continue
            seq=(a,)+child
        else:
            continue
        if not verify(h,p,capacity,legal,seq):
            raise AssertionError("invalid proof witness")
        return Proof("certified",seq,states)
    return Proof("budget_exhausted" if exhausted else "unknown",(),states)

def from_observation(obs,preferred=None,max_states=512):
    pool,cap=unseen_context(obs)
    return solve(obs.own_counts,pool,cap,obs.legal_actions,preferred=preferred,max_states=max_states)
