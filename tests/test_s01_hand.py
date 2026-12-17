import random
from functools import lru_cache
import pytest
from ddz_core.cards import counts_from_ranks, cards_to_counts, EMPTY_COUNTS
from ddz_core.rules import generate_plays, RuleConfig
from ddz_hand import HandAnalyzer, PartitionBudgetExceeded

@pytest.mark.parametrize("ranks,expected", [
    ([], 0), (["3","3","4","4","5","5","A","2"], 3),
    (["3","4","5","6","7"], 1), (["SJ","BJ"], 1),
    (["3","3","3","4","4","4","5","6"], 1),
])
def test_golden(ranks, expected):
    h = counts_from_ranks(*ranks)
    a = HandAnalyzer()
    plan = a.optimal_partition(h)
    assert len(plan) == expected
    for move in plan:
        assert move in generate_plays(h)
        h = tuple(x-y for x,y in zip(h, move.counts))
    assert h == EMPTY_COUNTS

def test_structure_loss():
    h = counts_from_ranks("3","3","4","4","5","5","A","2")
    a = HandAnalyzer()
    moves = generate_plays(h)
    for ranks, expected in [(("3","3","4","4","5","5"),0), (("3","3"),2), (("3",),3), (("A",),0)]:
        move = next(m for m in moves if m.counts == counts_from_ranks(*ranks))
        assert a.action_impact(h, move).extra_turns == expected

def test_crosscheck_unpruned_solver():
    rng = random.Random(602)
    for rules in (RuleConfig(), RuleConfig(repeated_airplane_single_wings=False)):
        @lru_cache(None)
        def oracle(hand):
            if not any(hand):
                return 0
            return min(1 + oracle(tuple(x-y for x,y in zip(hand,a.counts)))
                       for a in generate_plays(hand, config=rules))
        analyzer = HandAnalyzer(rules)
        for _ in range(30):
            h = cards_to_counts(rng.sample(range(54), rng.randint(1,8)))
            assert analyzer.min_turns(h) == oracle(h)

def test_budget_and_invalid():
    a = HandAnalyzer(max_states=1)
    with pytest.raises(PartitionBudgetExceeded):
        a.min_turns(counts_from_ranks("3","5","7"))
    with pytest.raises(ValueError):
        a.min_turns((5,) + (0,)*14)
