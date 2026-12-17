"""Exact minimum number of legal free leads, not a game-value estimator.

Only the actor's rank counts and the authoritative RuleConfig are required.
A deterministic anchor rank prunes equivalent partition permutations.
A per-analyzer bounded cache and an explicit state budget prevent silent
approximation. Budget exhaustion raises; callers must not invent a label.
"""
from dataclasses import dataclass
from functools import lru_cache

from ddz_core.actions import Action, ActionKind
from ddz_core.cards import check_counts
from ddz_core.rules import RuleConfig, generate_plays

class PartitionBudgetExceeded(RuntimeError):
    pass

@dataclass(frozen=True)
class ActionImpact:
    before: int
    after: int
    extra_turns: int

class HandAnalyzer:
    def __init__(self, rules: RuleConfig | None = None, *, max_states: int = 100_000,
                 cache_size: int = 32_768):
        if type(max_states) is not int or max_states < 1 or type(cache_size) is not int or cache_size < 1:
            raise ValueError("positive state and cache limits required")
        self.rules = rules or RuleConfig()
        self.max_states = max_states
        self._visited = 0
        self._solve = lru_cache(maxsize=cache_size)(self._solve_uncached)

    @staticmethod
    def _hand(counts):
        hand = check_counts(counts)
        if sum(hand) > 20:
            raise ValueError("a player hand cannot exceed 20 cards")
        return hand

    @staticmethod
    def _subtract(hand, action):
        return tuple(h - a for h, a in zip(hand, action.counts))

    def _solve_uncached(self, hand):
        self._visited += 1
        if self._visited > self.max_states:
            raise PartitionBudgetExceeded("exact partition state budget exceeded")
        if not any(hand):
            return ()
        moves = generate_plays(hand, config=self.rules)
        # If the hand is itself a legal play, one move is optimal.
        full = next((a for a in moves if a.counts == hand), None)
        if full is not None:
            return (full,)
        anchor = next(i for i, n in enumerate(hand) if n)
        best = None
        seen = set()
        for action in reversed(moves):
            if not action.counts[anchor] or action.counts in seen:
                continue
            seen.add(action.counts)
            rest = self._subtract(hand, action)
            tail = self._solve(rest)
            candidate = (action,) + tail
            if best is None or len(candidate) < len(best):
                best = candidate
                if len(best) == 2:
                    break
        if best is None:
            raise AssertionError("nonempty hand has no legal anchor play")
        return best

    def optimal_partition(self, counts) -> tuple[Action, ...]:
        hand = self._hand(counts)
        self._visited = 0
        return self._solve(hand)

    def min_turns(self, counts) -> int:
        return len(self.optimal_partition(counts))

    def action_impact(self, counts, action: Action) -> ActionImpact:
        hand = self._hand(counts)
        if action.kind != ActionKind.PLAY or action not in generate_plays(hand, config=self.rules):
            raise ValueError("expected a legal PLAY from this hand")
        self._visited = 0
        before = len(self._solve(hand))
        after = len(self._solve(self._subtract(hand, action)))
        return ActionImpact(before, after, 1 + after - before)

    def compare_actions(self, counts, actions) -> tuple[ActionImpact, ...]:
        """One aggregate state budget for the entire legal-candidate comparison."""
        hand = self._hand(counts)
        actions = tuple(actions)
        legal = set(generate_plays(hand, config=self.rules))
        if not actions or any(a not in legal for a in actions):
            raise ValueError("expected nonempty legal PLAY candidates")
        self._visited = 0
        before = len(self._solve(hand))
        results = []
        for action in actions:
            after = len(self._solve(self._subtract(hand, action)))
            results.append(ActionImpact(before, after, 1 + after - before))
        return tuple(results)

    def cache_info(self):
        return self._solve.cache_info()

    def clear_cache(self):
        self._solve.cache_clear()
