"""Deterministic bounded-cost hand features for the experimental V3 schema.

Exact for <=10 cards; largest-first legal decomposition is an upper bound for
larger hands. No cache-dependent budget fallbacks and no hidden information.
Only an exact-before/exact-after pair can label a structural loss.
"""
from functools import lru_cache
from threading import local
from ddz_core.rules import generate_plays
from ddz_core.actions import ActionKind
from .partition import HandAnalyzer

EXACT_LIMIT = 10
_local = local()

def _analyzer():
    if not hasattr(_local, 'analyzer'):
        _local.analyzer = HandAnalyzer(max_states=100_000, cache_size=16_384)
    return _local.analyzer

@lru_cache(maxsize=16_384)
def hand_summary(hand):
    if sum(hand) <= EXACT_LIMIT:
        return _analyzer().min_turns(hand), True
    count = 0
    rest = hand
    while any(rest):
        action = generate_plays(rest)[-1]
        rest = tuple(x-y for x,y in zip(rest,action.counts))
        count += 1
    return count, False

def state_features(hand):
    turns, exact = hand_summary(hand)
    return (turns / 20, float(exact))

def action_features(hand, action):
    if action.kind != ActionKind.PLAY:
        return (0., 0., 0., 0.)
    after = tuple(x-y for x,y in zip(hand, action.counts))
    before, exact_before = hand_summary(hand)
    remaining, exact_after = hand_summary(after)
    known = exact_before and exact_after
    return (remaining / 20, float(exact_after),
            (1 + remaining - before) / 20 if known else 0., float(known))
