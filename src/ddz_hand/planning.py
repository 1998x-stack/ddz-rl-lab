"""Exact top-k unordered free-lead partitions, under an explicit budget.

Each partition is canonical: groups sorted by first used rank, then counts.
This is structural planning, not turn order, control probability or game value.
"""
from dataclasses import dataclass
from functools import lru_cache
from ddz_core.actions import PatternKind
from ddz_core.cards import check_counts
from ddz_core.rules import RuleConfig, generate_plays
from .fast_partition import pack, fits
from .partition import PartitionBudgetExceeded

@dataclass(frozen=True)
class Plan:
    groups: tuple
    turns: int
    bombs: int
    high_singles: int

def top_plans(counts, *, k=5, max_states=20000, rules=None):
    hand=check_counts(counts)
    if sum(hand)>20 or type(k) is not int or not 1<=k<=10 or type(max_states) is not int or max_states<1:
        raise ValueError("invalid k, hand or budget")
    rules=rules or RuleConfig()
    unique={}
    for a in generate_plays(hand,config=rules):
        unique.setdefault(a.counts,a)
    actions=sorted(unique.values(),key=lambda a:(next(i for i,n in enumerate(a.counts) if n),a.counts))
    packed=[pack(a.counts) for a in actions]
    first=[next(i for i,n in enumerate(a.counts) if n) for a in actions]
    by_rank=[[i for i,r in enumerate(first) if r==j] for j in range(15)]
    visited=0
    @lru_cache(maxsize=max_states)
    def search(state,lower):
        nonlocal visited
        visited+=1
        if visited>max_states:
            raise PartitionBudgetExceeded("top-k state budget exceeded")
        if not state:
            return ((),)
        anchor=next(i for i in range(15) if (state>>(4*i))&15)
        best=[]
        for i in by_rank[anchor]:
            if i<lower or not fits(state,packed[i]):
                continue
            for tail in search(state-packed[i],i):
                best.append((i,)+tail)
            best=sorted(best,key=lambda p:(len(p),p))[:k]
        return tuple(best)
    result=[]
    for ids in search(pack(hand),0):
        groups=tuple(actions[i] for i in ids)
        bombs=sum(a.pattern_key[0] in (PatternKind.BOMB.value,PatternKind.ROCKET.value) for a in groups)
        high=sum(a.pattern_key[0]==PatternKind.SINGLE.value and a.pattern_key[1]>=11 for a in groups)
        result.append(Plan(groups,len(groups),bombs,high))
    return tuple(result)
