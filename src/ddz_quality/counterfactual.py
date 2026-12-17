"""Information-set paired rollout diagnostics, not an optimal-policy oracle.

Sample hidden physical allocations uniformly subject to known cards, public
bottom cards and seat sizes. Does NOT infer from bidding or prior actions.
Only run offline on a verified replay prefix. Policies get redacted observations.
"""
import math
import random
from ddz_core.actions import ActionKind
from ddz_core.cards import full_deck
from ddz_core.state import Phase, Team
from ddz_env.baselines import reasonable_action_index

def sample_world(engine, rng):
    s=engine.state
    if s.phase!=Phase.PLAY or s.current_seat is None:
        raise ValueError("requires a play decision")
    seat=s.current_seat
    obs=engine.observe(seat)
    # These physical IDs are public in PLAYED/LANDLORD_GRANTED events.
    played={c for ev in obs.public_events if ev.kind=="PLAYED" for c in ev.public["physical_cards"]}
    bottom=set(next(ev.public["public_bottom_cards"] for ev in reversed(obs.public_events) if ev.kind=="LANDLORD_GRANTED"))
    own=set(obs.own_physical_cards)
    pool=set(full_deck())-played-own
    reserved=(bottom-played-own) if seat!=s.landlord else set()
    if not reserved<=pool:
        raise ValueError("inconsistent public bottom cards")
    free=sorted(pool-reserved)
    rng.shuffle(free)
    world=engine.clone()
    for other in range(3):
        if other==seat:
            continue
        fixed=sorted(reserved) if other==s.landlord else []
        n=obs.remaining_counts[other]-len(fixed)
        if n<0 or n>len(free):
            raise ValueError("inconsistent remaining counts")
        world.state.hands[other]=sorted(fixed+free[:n])
        del free[:n]
    if free:
        raise ValueError("unassigned cards")
    world.assert_invariants()
    assert world.observe(seat)==obs
    return world

def rollout(world, action, team, rng_seed, policy=None, max_steps=200):
    e=world.clone()
    e.step(action)
    rngs=[random.Random(rng_seed*3+i) for i in range(3)]
    for _ in range(max_steps):
        if e.state.phase==Phase.FINISHED:
            if e.state.winner is None or e.state.truncated:
                return None
            return int(e.state.winner==team)
        obs=e.observe(e.state.current_seat,event_limit=16)
        idx=(reasonable_action_index(obs,rngs[obs.seat]) if policy is None
             else policy.act(obs,rngs[obs.seat],0.).local_index)
        e.step(obs.legal_actions[idx])
    if e.state.phase==Phase.FINISHED and e.state.winner is not None and not e.state.truncated:
        return int(e.state.winner==team)
    return None

def compare(engine, chosen, alternative, *, samples=128, seed=82026, policy=None, max_steps=200, alpha=.05, belief_predictor=None):
    if type(samples) is not int or samples<2 or not 0<alpha<1 or max_steps<1:
        raise ValueError("invalid rollout settings")
    if chosen==alternative or chosen not in engine.legal_actions() or alternative not in engine.legal_actions():
        raise ValueError("two distinct legal actions required")
    if engine.state.phase!=Phase.PLAY:
        raise ValueError("play phase only")
    team=Team.LANDLORD if engine.state.current_seat==engine.state.landlord else Team.FARMERS
    rng=random.Random(seed)
    sampler=None
    if belief_predictor is not None:
        from ddz_belief.sampler import prepare_sampler
        sampler=prepare_sampler(engine,belief_predictor)
    pairs=[]
    for i in range(samples):
        world=sample_world(engine,rng) if sampler is None else sampler(rng)
        common=rng.getrandbits(48)
        a=rollout(world,chosen,team,common,policy,max_steps)
        b=rollout(world,alternative,team,common,policy,max_steps)
        if a is not None and b is not None:
            pairs.append((a,b))
    n=len(pairs)
    result={"requested":samples,"completed":n,"censored":samples-n,"seed":seed,
            "sampler":"uniform_public_card_constraints_v1" if sampler is None else "supplied_belief_posterior_v1","policy":"reasonable" if policy is None else "supplied_frozen_policy",
            "chosen_wins":sum(a for a,b in pairs),"alternative_wins":sum(b for a,b in pairs),
            "delta":None,"ci":None,"label":"inconclusive"}
    if n==samples:
        delta=sum(b-a for a,b in pairs)/n
        # Paired difference in [-1,1], conservative Hoeffding interval.
        radius=math.sqrt(2*math.log(2/alpha)/n)
        lo,hi=max(-1.,delta-radius),min(1.,delta+radius)
        result.update(delta=delta,ci=[lo,hi],label="alternative_supported_under_rollout" if lo>0 else
                      "chosen_supported_under_rollout" if hi<0 else "inconclusive")
    return result
