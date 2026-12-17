"""Offline replay-prefix fixtures and public-only tactical annotations."""
from dataclasses import dataclass
import random
from ddz_core.actions import ActionKind
from ddz_core.state import Phase
from ddz_env.environment import DDZEnv
from ddz_hand.exact_features import partition_summary
from ddz_hand.control import guaranteed_control,unseen_context
from ddz_belief.endgame_search import eligibility,SearchBudget

@dataclass(frozen=True)
class Fixture:
    seed:int
    prefix:tuple
    base:int
    tags:tuple
    certified:tuple
    losses:tuple
    digest:str

def annotate(obs,base):
    pool,cap=unseen_context(obs)
    plan,exact=partition_summary(obs.own_counts)
    certified=[]
    losses=[]
    for i,a in enumerate(obs.legal_actions):
        if a.kind!=ActionKind.PLAY:
            losses.append(None)
            continue
        after=tuple(n-k for n,k in zip(obs.own_counts,a.counts))
        rem,known=partition_summary(after)
        losses.append(1+len(rem)-len(plan) if exact and known else None)
        # A concrete complete partition is sufficient even if not minimal.
        if not any(after) or (guaranteed_control(a,pool,cap) and
                sum(not guaranteed_control(g,pool,cap) for g in rem)<=1):
            certified.append(i)
    tags=[]
    valid=[v for v in losses if v is not None]
    if valid and losses[base] is not None and losses[base]>min(valid):
        tags.append("avoidable_structure_loss")
    if obs.legal_actions[base].kind==ActionKind.PASS:
        tags.append("baseline_pass")
    if obs.seat!=obs.landlord and obs.last_play_seat is not None and obs.last_play_seat!=obs.landlord:
        tags.append("teammate_lead")
    enemies=[s for s in range(3) if s!=obs.seat and (obs.seat==obs.landlord or s==obs.landlord)]
    if min(obs.remaining_counts[s] for s in enemies)<=2:
        tags.append("urgent_enemy")
    if certified:
        tags.append("certified_finish")
        if base not in certified:
            tags.append("baseline_misses_witness")
    if not tags:
        tags.append("general")
    return tuple(tags),tuple(certified),tuple(losses)

def collect(base,opponent,start,deals,budget=SearchBudget(),*,first_only=True):
    """Alternate candidate role; first-only for inference, all for stress corpus."""
    fixtures=[]
    for i in range(deals):
        env=DDZEnv(start+i)
        prefix=[]
        rngs=[random.Random(0x51A0+i*31+s) for s in range(3)]
        landlord_side=i%2==0
        for _ in range(200):
            if env.done:
                break
            o=env.current_observation()
            if o.phase!=Phase.PLAY:
                kind=ActionKind.CALL if o.phase==Phase.CALL else ActionKind.DECLINE_ROB
                idx=next(j for j,a in enumerate(o.legal_actions) if a.kind==kind)
            else:
                ours=(o.seat==o.landlord)==landlord_side
                idx=(base if ours else opponent).act(env.current_observation(event_limit=16),rngs[o.seat],0.).local_index
                if ours and eligibility(o,budget)=="eligible":
                    tags,certified,losses=annotate(o,idx)
                    fixtures.append(Fixture(start+i,tuple(prefix),idx,tags,certified,losses,env.engine.state_digest()))
                    if first_only:
                        break
            prefix.append(idx)
            env.step(idx,include_digest=False)
        else:
            raise RuntimeError("fixture collection exceeded step cap")
    return fixtures

def restore(fixture):
    env=DDZEnv(fixture.seed)
    for idx in fixture.prefix:
        env.step(idx,include_digest=False)
    if env.engine.state_digest()!=fixture.digest:
        raise ValueError("fixture replay digest mismatch")
    return env.engine
