import random
from ddz_core.cards import cards_to_counts,counts_from_ranks
from ddz_core.rules import generate_plays,pattern_from_action,beats
from ddz_hand import HandAnalyzer
from ddz_hand.exact_features import partition_summary,state_features,action_features
from ddz_hand.control import guaranteed_control,unseen_context,rank_plans
from ddz_env.environment import DDZEnv
from ddz_core.state import Phase
from ddz_core.actions import ActionKind

def test_full_hand_exact_and_deterministic():
    h=counts_from_ranks("3","3","4","4","5","5","6","6","7","7","8","8","9","9","10","10","J","J","A","2")
    assert state_features(h)==(3/20,1.)
    result=partition_summary(h)
    partition_summary.cache_clear()
    assert partition_summary(h)==result
    a=next(a for a in generate_plays(h) if a.counts==counts_from_ranks("A"))
    assert action_features(h,a)==(2/20,1.,0.,1.)

def test_certificate_conservative_against_exact_replies():
    rng=random.Random(32026)
    for _ in range(80):
        deck=rng.sample(range(54),20)
        hand=cards_to_counts(deck[:10]); pool=cards_to_counts(deck[10:])
        capacity=rng.randint(1,10)
        for action in generate_plays(hand):
            if guaranteed_control(action,pool,capacity):
                assert not any(sum(reply.counts)<=capacity and beats(pattern_from_action(reply),pattern_from_action(action))
                               for reply in generate_plays(pool))

def test_bomb_and_rocket_control():
    rocket=generate_plays(counts_from_ranks("SJ","BJ"))[-1]
    bomb=generate_plays(counts_from_ranks("3","3","3","3"))[-1]
    assert guaranteed_control(rocket,counts_from_ranks("4","4","4","4"),4)
    assert not guaranteed_control(bomb,counts_from_ranks("SJ","BJ"),2)
    assert guaranteed_control(bomb,counts_from_ranks("4","4","4","4"),3)

def test_control_plan_and_context():
    from ddz_env.encoding import encode_observation_v4,encode_observation_v5,encode_action_v5,observation_size_v5,action_size_v5
    env=DDZEnv(72)
    while env.current_observation().phase!=Phase.PLAY:
        obs=env.current_observation()
        kind=ActionKind.CALL if obs.phase==Phase.CALL else ActionKind.DECLINE_ROB
        env.step(next(i for i,a in enumerate(obs.legal_actions) if a.kind==kind))
    obs=env.current_observation()
    pool,cap=unseen_context(obs)
    assert sum(pool)==34 and cap==17
    assert len(encode_observation_v5(obs))==observation_size_v5()
    assert encode_observation_v5(obs)[:len(encode_observation_v4(obs))]==encode_observation_v4(obs)
    for a in obs.legal_actions:
        v=encode_action_v5(obs,a)
        assert len(v)==action_size_v5() and all(0<=x<=1 for x in v)
    # A small public-consistent planning fixture derived from a real endgame.
    from ddz_env.baselines import reasonable_action_index
    rng=random.Random(72)
    while not env.done:
        obs=env.current_observation()
        if sum(obs.own_counts)<=8:
            plans=rank_plans(obs,k=3)
            assert plans[0].turns==HandAnalyzer().min_turns(obs.own_counts)
            assert all(p.guaranteed_groups+p.uncertified_groups==p.turns for p in plans)
            break
        env.step(reasonable_action_index(obs,rng))


def test_certified_finish_sequence():
    from ddz_hand.control import certified_finish_sequence
    def group(*ranks):
        h=counts_from_ranks(*ranks)
        return next(a for a in generate_plays(h) if a.counts==h)
    high=group("BJ")
    low=group("3")
    other_low=group("4")
    pool=counts_from_ranks("A","2")
    assert certified_finish_sequence((low,high),(low,high),pool,2)==(high,low)
    assert certified_finish_sequence((low,high),(low,),pool,2) is None
    assert certified_finish_sequence((low,other_low,high),(high,),pool,2) is None
    assert certified_finish_sequence((low,),(low,),pool,2)==(low,)
