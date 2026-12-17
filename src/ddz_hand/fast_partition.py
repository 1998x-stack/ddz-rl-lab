"""Root-candidate reuse and packed-state exact partition search.

Every legal subhand play is also a legal root-hand play. Four bits per rank,
with a guard bit in each nibble, permit componentwise feasibility checks.
No assumptions about which card combinations are strategically preferable.
"""
from functools import lru_cache
from ddz_core.cards import check_counts
from ddz_core.rules import RuleConfig, generate_plays
from .partition import PartitionBudgetExceeded

_GUARD = sum(8 << (4*i) for i in range(15))

def pack(counts):
    return sum(n << (4*i) for i,n in enumerate(counts))

def fits(state, move):
    return ((state | _GUARD) - move) & _GUARD == _GUARD

class PackedPartition:
    def __init__(self, counts, rules=None, *, max_states=20000):
        self.hand=check_counts(counts)
        if sum(self.hand)>20 or type(max_states) is not int or max_states<1:
            raise ValueError("invalid hand or budget")
        self.rules=rules or RuleConfig()
        self.root=pack(self.hand)
        self.max_states=max_states
        unique={}
        for a in reversed(generate_plays(self.hand, config=self.rules)):
            unique.setdefault(pack(a.counts),a)
        self.moves=unique
        self.by_rank=tuple(tuple(m for m,a in unique.items() if a.counts[i]) for i in range(15))
        self.visited=0
        self._solve=lru_cache(maxsize=max_states)(self._uncached)

    def _uncached(self,state):
        self.visited+=1
        if self.visited>self.max_states:
            raise PartitionBudgetExceeded("packed partition state budget exceeded")
        if not state:
            return ()
        if state in self.moves:
            return (state,)
        anchor=min((i for i in range(15) if (state>>(4*i))&15),key=lambda i:len(self.by_rank[i]))
        best=None
        for m in self.by_rank[anchor]:
            if fits(state,m):
                tail=self._solve(state-m)
                if best is None or len(tail)+1<len(best):
                    best=(m,)+tail
                    if len(best)==2:
                        break
        if best is None:
            raise AssertionError("missing single-card move")
        return best

    def solve(self):
        self.visited=0
        return tuple(self.moves[m] for m in self._solve(self.root))
