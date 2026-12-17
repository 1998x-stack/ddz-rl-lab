"""Conservative control certificates from public card counts, no hidden hands.

A pooled unseen-card superset can contain combinations that no actual opponent
holds. For complex attachments we deliberately overestimate possible replies.
If even this superset cannot beat a play, that play is guaranteed unbeatable
by a single legal reply. The converse is unknown, not 'will be beaten'.
"""
from dataclasses import dataclass
from functools import lru_cache
from ddz_core.actions import ActionKind, PatternKind
from ddz_core.cards import FULL_COUNTS
from ddz_core.state import Phase
from .exact_features import partition_summary
from .planning import top_plans

_CHAIN={PatternKind.STRAIGHT:1,PatternKind.PAIR_CHAIN:2,PatternKind.TRIPLE_CHAIN:3,
        PatternKind.AIRPLANE_SINGLE:3,PatternKind.AIRPLANE_PAIR:3}
_CORE={PatternKind.SINGLE:1,PatternKind.PAIR:2,PatternKind.TRIPLE:3,
       PatternKind.TRIPLE_SINGLE:3,PatternKind.TRIPLE_PAIR:3,
       PatternKind.FOUR_TWO_SINGLE:4,PatternKind.FOUR_TWO_PAIR:4}

def unseen_context(obs):
    if obs.phase!=Phase.PLAY:
        raise ValueError("play observation required")
    pool=tuple(total-own-sum(p[i] for p in obs.played_counts_by_seat)
               for i,(total,own) in enumerate(zip(FULL_COUNTS,obs.own_counts)))
    capacity=max(obs.remaining_counts[s] for s in range(3) if s!=obs.seat)
    if any(n<0 for n in pool) or sum(pool)!=sum(obs.remaining_counts[s] for s in range(3) if s!=obs.seat):
        raise ValueError("inconsistent public card inventory")
    return pool,capacity

def guaranteed_control(action,pool,capacity):
    """Sufficient certificate, never a probability; all other seats included."""
    if action.kind!=ActionKind.PLAY:
        return False
    kind,rank,length=action.pattern_key
    kind=PatternKind(kind)
    if kind==PatternKind.ROCKET:
        return True
    if capacity>=2 and pool[13] and pool[14]:
        return False
    if capacity>=4:
        if any(pool[r]==4 and (kind!=PatternKind.BOMB or r>rank) for r in range(13)):
            return False
    if kind==PatternKind.BOMB or sum(action.counts)>capacity:
        return True
    if kind in _CHAIN:
        qty=_CHAIN[kind]
        return not any(all(pool[r]>=qty for r in range(end-length+1,end+1))
                       for end in range(rank+1,12))
    qty=_CORE[kind]
    end=15 if kind==PatternKind.SINGLE else 13
    return not any(pool[r]>=qty for r in range(rank+1,end))

def bombs(hand):
    return sum(n==4 for n in hand[:13])

def rocket(hand):
    return int(bool(hand[13] and hand[14]))

@lru_cache(maxsize=8192)
def resources(hand,pool,capacity):
    plan,_=partition_summary(hand)
    controls=sum(guaranteed_control(a,pool,capacity) for a in plan)
    top_rank=max((i for i,n in enumerate(pool) if n),default=-1)
    # Rank-only advantage; bombs may still beat these cards.
    top_cards=sum(hand[top_rank+1:])
    return (bombs(hand),rocket(hand),top_cards,controls,len(plan)-controls)

def state_features(obs):
    pool,cap=unseen_context(obs)
    b,r,t,c,u=resources(obs.own_counts,pool,cap)
    return (b/5,r,t/20,c/20,u/20)

def action_features(obs,action):
    if obs.phase!=Phase.PLAY:
        return (0.,)*7
    pool,cap=unseen_context(obs)
    hand=obs.own_counts
    after=tuple(x-y for x,y in zip(hand,action.counts))
    b,r,t,c,u=resources(after,pool,cap)
    # Exclude an intact bomb deliberately played from 'split' count.
    broken=sum(n==4 and 0<used<4 for n,used in zip(hand,action.counts))
    return (float(guaranteed_control(action,pool,cap)),broken/5,b/5,r,t/20,c/20,u/20)

@dataclass(frozen=True)
class ControlPlan:
    groups: tuple
    turns: int
    guaranteed_groups: int
    uncertified_groups: int
    bomb_groups: int

def rank_plans(obs,*,k=5,max_states=20000):
    """Rerank exact structural top-k, NOT global control optimum or play order."""
    pool,cap=unseen_context(obs)
    ranked=[]
    for plan in top_plans(obs.own_counts,k=k,max_states=max_states):
        controls=sum(guaranteed_control(a,pool,cap) for a in plan.groups)
        ranked.append(ControlPlan(plan.groups,plan.turns,controls,plan.turns-controls,plan.bombs))
    return tuple(sorted(ranked,key=lambda p:(p.turns,-p.guaranteed_groups,-p.bomb_groups)))


def certified_finish_sequence(groups,legal_actions,pool,capacity):
    """Sufficient finish witness for a complete, valid disjoint partition.

    All groups except the final one must be unbeatable. First action must
    be currently legal; later turns are free leads after two forced passes.
    Assumes ordinary terminal win upon empty hand. None means unknown.
    """
    groups=tuple(groups)
    legal=set(legal_actions)
    if not groups:
        return None
    if len(groups)==1:
        return groups if groups[0] in legal else None
    certified=[a for a in groups if guaranteed_control(a,pool,capacity)]
    uncertified=[a for a in groups if not guaranteed_control(a,pool,capacity)]
    if len(uncertified)>1:
        return None
    first=next((a for a in certified if a in legal),None)
    if first is None:
        return None
    certified.remove(first)
    return (first,)+tuple(certified)+tuple(uncertified)

def finish_witness(obs,*,k=5,max_states=20000):
    """Try the structural top-k plans; never a proof of no winning sequence."""
    pool,cap=unseen_context(obs)
    for plan in rank_plans(obs,k=k,max_states=max_states):
        seq=certified_finish_sequence(plan.groups,obs.legal_actions,pool,cap)
        if seq is not None:
            return seq
    return None
