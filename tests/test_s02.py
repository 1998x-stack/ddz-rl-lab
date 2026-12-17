import random
import pytest
from ddz_core.cards import cards_to_counts,counts_from_ranks
from ddz_core.rules import generate_plays,RuleConfig
from ddz_core.state import Phase
from ddz_core.actions import ActionKind
from ddz_env.environment import DDZEnv
from ddz_hand import HandAnalyzer,PartitionBudgetExceeded
from ddz_hand.fast_partition import PackedPartition,pack,fits
from ddz_hand.planning import top_plans
from ddz_hand.solver_benchmark import benchmark
from ddz_quality.counterfactual import sample_world,compare
from ddz_external.douzero_adapter import action_map,parity,RuleParityError,cards

def test_packed_fits():
    rng=random.Random(82026)
    for _ in range(500):
        a=cards_to_counts(rng.sample(range(54),rng.randrange(21)))
        b=cards_to_counts(rng.sample(range(54),rng.randrange(21)))
        assert fits(pack(a),pack(b))==all(x>=y for x,y in zip(a,b))

def test_exact_and_top_k():
    rng=random.Random(82027)
    for rules in (RuleConfig(),RuleConfig(repeated_airplane_single_wings=False)):
        for _ in range(25):
            h=cards_to_counts(rng.sample(range(54),rng.randrange(1,10)))
            assert len(PackedPartition(h,rules).solve())==HandAnalyzer(rules).min_turns(h)
    h=counts_from_ranks("3","3","4","4","5","5","A","2")
    plans=top_plans(h,k=5)
    assert len(plans)==5 and plans[0].turns==3
    assert len({tuple(sorted(a.counts for a in p.groups)) for p in plans})==5
    assert [p.turns for p in plans]==sorted(p.turns for p in plans)
    for plan in plans:
        rest=h
        for action in plan.groups:
            assert action in generate_plays(rest)
            rest=tuple(x-y for x,y in zip(rest,action.counts))
        assert not any(rest)
    with pytest.raises(PartitionBudgetExceeded):
        top_plans(h,max_states=1)

def test_benchmark():
    r=benchmark(20,max_states=100)
    assert sum(x["cases"] for x in r["by_size"].values())==20

def play_start(seed=17):
    env=DDZEnv(seed)
    while env.current_observation().phase!=Phase.PLAY:
        obs=env.current_observation()
        kind=ActionKind.CALL if obs.phase==Phase.CALL else ActionKind.DECLINE_ROB
        env.step(next(i for i,a in enumerate(obs.legal_actions) if a.kind==kind))
    return env

def test_public_sampling_and_paired_rollout():
    env=play_start()
    e=env.engine
    obs=e.observe(e.state.current_seat)
    a=sample_world(e,random.Random(1))
    b=sample_world(e,random.Random(2))
    assert a.observe(obs.seat)==b.observe(obs.seat)==obs
    assert a.state.hands!=b.state.hands
    # Identical observations must yield identical sampling independent of truth.
    assert sample_world(a,random.Random(3)).state.hands==sample_world(b,random.Random(3)).state.hands
    r=compare(e,obs.legal_actions[0],obs.legal_actions[1],samples=4,seed=7)
    assert r==compare(a,obs.legal_actions[0],obs.legal_actions[1],samples=4,seed=7)
    assert r["completed"]==4 and r["ci"] is not None
    assert r["label"]=="inconclusive"

def test_rank_mapping_parity():
    h=counts_from_ranks("3","4","A","2","SJ","BJ")
    assert cards(h)==[3,4,14,17,20,30]
    actions=generate_plays(h)
    assert parity(actions,[cards(a.counts) for a in actions])==action_map(actions)
    with pytest.raises(RuleParityError):
        parity(actions,[])
