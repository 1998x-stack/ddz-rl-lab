import random
from ddz_core.cards import counts_from_ranks
from ddz_core.rules import generate_plays
from ddz_hand.features import state_features, action_features
from ddz_hand.benchmark import generate_cases, run_benchmark
from ddz_quality.hand_audit import audit_hand_replay
from ddz_env.baselines import play_episode

def test_features_exact_and_proxy():
    h=counts_from_ranks("3","3","4","4","5","5","A","2")
    assert state_features(h)==(3/20,1.)
    a=next(a for a in generate_plays(h) if a.counts==counts_from_ranks("3"))
    assert action_features(h,a)==(5/20,1.,3/20,1.)
    big=counts_from_ranks("3","3","4","4","5","5","6","6","7","7","8")
    assert state_features(big)[1]==0.
    a=generate_plays(big)[-1]
    assert action_features(big,a)[-1]==0.

def test_benchmark_smoke():
    assert list(generate_cases(40,1))==list(generate_cases(40,1))
    r=run_benchmark(8,seed=1)
    assert all(x["passed"] for x in r["golden"])
    assert r["counts"]=={"exact":8}

def test_completed_replay_audit():
    env,_=play_episode(12)
    r=audit_hand_replay(env.export_replay(),max_states=20)
    assert sum(c["decisions"] for c in r["roles"].values())>0
    for c in r["roles"].values():
        assert c.get("exact_compared",0)+c.get("budget_exceeded",0)==c.get("play_actions",0)


def test_comparison_matches_individual_impacts():
    from ddz_hand import HandAnalyzer
    a=HandAnalyzer()
    h=counts_from_ranks("3","3","4","4","5","5","A","2")
    moves=generate_plays(h)
    assert a.compare_actions(h,moves)==tuple(a.action_impact(h,m) for m in moves)
