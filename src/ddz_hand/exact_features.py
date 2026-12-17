"""V4: full-size packed partition features with deterministic budget fallback.

Each unique hand is solved independently with a fixed state budget; cache
hits cannot change a feature's exactness. Default house rules only.
"""
from functools import lru_cache
from ddz_core.actions import ActionKind
from ddz_core.rules import generate_plays
from .fast_partition import PackedPartition
from .partition import PartitionBudgetExceeded

STATE_BUDGET=2000

@lru_cache(maxsize=8192)
def partition_summary(hand):
    solver=PackedPartition(hand,max_states=STATE_BUDGET)
    try:
        return solver.solve(),True
    except PartitionBudgetExceeded:
        rest=hand
        plan=[]
        while any(rest):
            move=generate_plays(rest)[-1]
            plan.append(move)
            rest=tuple(x-y for x,y in zip(rest,move.counts))
        return tuple(plan),False
    finally:
        solver._solve.cache_clear()

def state_features(hand):
    plan,exact=partition_summary(hand)
    return (len(plan)/20,float(exact))

def action_features(hand,action):
    if action.kind!=ActionKind.PLAY:
        return (0.,0.,0.,0.)
    after=tuple(x-y for x,y in zip(hand,action.counts))
    plan,exact=partition_summary(hand)
    rem,exact_after=partition_summary(after)
    known=exact and exact_after
    return (len(rem)/20,float(exact_after),
            (1+len(rem)-len(plan))/20 if known else 0.,float(known))
